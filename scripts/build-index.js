// Builds the RAG index from the PDFs in docs/.
//
//   node scripts/build-index.js                      parse + embed with the configured model
//   node scripts/build-index.js --models a,b --dims 768   embed with several models (evaluation)
//   node scripts/build-index.js --parse-only
//
// Outputs (rag/index/):
//   chunks.json                 every provision chunk with its metadata
//   vectors.<model>-<dims>.i8   int8-quantised, L2-normalised embeddings (row order = chunks.json)
//   meta.json                   what was built, from what, when
//   cache/                      float32 embeddings keyed by content hash (git-ignored), so a
//                               rebuild only pays for provisions whose text changed
require('dotenv').config();
const fs = require('fs');
const path = require('path');
const crypto = require('crypto');
const config = require('../rag/config');
const { extractPages } = require('../rag/ingest/pdfText');
const { parseAct } = require('../rag/ingest/parseAct');
const { chunkUnits, contextualText } = require('../rag/ingest/chunker');
const { embed, estimateTokens, isLocal, modelTag } = require('../rag/embedder');
const { save } = require('../rag/vectorStore');
const { buildCrossref } = require('../rag/ingest/crossref');

const args = process.argv.slice(2);
const arg = name => {
  const i = args.indexOf(name);
  return i >= 0 ? args[i + 1] : null;
};
const models = (arg('--models') || config.embedding.model).split(',');
const dims = Number(arg('--dims')) || config.embedding.dims;
const INDEX = config.paths.index;
const CACHE = path.join(INDEX, 'cache');

const sha = s => crypto.createHash('sha1').update(s).digest('hex');

async function parseCorpus() {
  const manifest = JSON.parse(fs.readFileSync(path.join(config.paths.docs, 'manifest.json'), 'utf8'));
  const chunks = [];
  const report = [];
  for (const doc of manifest.documents) {
    const { pages } = await extractPages(fs.readFileSync(path.join(config.paths.docs, doc.file)));
    const { units, tocNumbers } = parseAct(pages, doc);
    const found = new Set(units.filter(u => u.unitType === doc.unit).map(u => u.number));
    const covered = tocNumbers.filter(n => found.has(n)).length;
    const docChunks = chunkUnits(units, doc);
    chunks.push(...docChunks);
    report.push({ id: doc.id, pages: pages.length, provisions: found.size, toc: tocNumbers.length, tocCovered: covered, chunks: docChunks.length });
    console.log(`parsed ${doc.id.padEnd(55)} ${String(docChunks.length).padStart(5)} chunks  toc ${covered}/${tocNumbers.length}`);
  }
  return { chunks, report };
}

function loadCache(tag) {
  const meta = path.join(CACHE, `${tag}.json`);
  const bin = path.join(CACHE, `${tag}.f32`);
  const cache = new Map();
  if (!fs.existsSync(meta) || !fs.existsSync(bin)) return cache;
  const { hashes, dims: d } = JSON.parse(fs.readFileSync(meta, 'utf8'));
  const buf = fs.readFileSync(bin);
  const all = new Float32Array(buf.buffer, buf.byteOffset, buf.length / 4);
  hashes.forEach((h, i) => cache.set(h, all.slice(i * d, (i + 1) * d)));
  return cache;
}

function saveCache(tag, hashes, vectors) {
  fs.mkdirSync(CACHE, { recursive: true });
  const d = vectors[0].length;
  const all = new Float32Array(vectors.length * d);
  vectors.forEach((v, i) => all.set(v, i * d));
  fs.writeFileSync(path.join(CACHE, `${tag}.f32`), Buffer.from(all.buffer));
  fs.writeFileSync(path.join(CACHE, `${tag}.json`), JSON.stringify({ dims: d, hashes }));
}

async function embedCorpus(chunks, model) {
  const tag = modelTag(model, dims);
  const inputs = chunks.map(c => ({ title: `${c.short} ${c.label}${c.heading ? ' — ' + c.heading : ''}`, text: contextualText(c) }));
  const hashes = inputs.map(x => sha(`${model}|${dims}|${x.title}|${x.text}`));
  const cache = loadCache(tag);
  const vectors = hashes.map(h => cache.get(h) || null);
  const todo = vectors.map((v, i) => (v ? -1 : i)).filter(i => i >= 0);
  console.log(`${tag}: ${chunks.length - todo.length} cached, ${todo.length} to embed`);

  if (isLocal(model)) {
    // On-device: no quota to respect, just checkpoint regularly.
    const started = Date.now();
    for (let s = 0; s < todo.length; s += 512) {
      const batch = todo.slice(s, s + 512);
      const out = await embed(batch.map(i => inputs[i]), { model, dims, task: 'document' });
      batch.forEach((idx, j) => (vectors[idx] = out[j]));
      saveCache(tag, hashes.filter((h, i) => vectors[i]), vectors.filter(Boolean));
      console.log(`  ${tag}: ${Math.min(s + 512, todo.length)}/${todo.length} (${((Date.now() - started) / 60000).toFixed(1)} min)`);
    }
    saveCache(tag, hashes, vectors);
    save(path.join(INDEX, `vectors.${tag}.i8`), vectors);
    return tag;
  }

  // One batch per minute, sized to stay under both per-minute quotas (texts and tokens).
  const { textsPerMinute, tokensPerMinute } = config.embedding;
  const tokenBudget = Math.floor(tokensPerMinute * 0.9);
  const started = Date.now();
  let done = 0;
  let batchNo = 0;
  for (let s = 0; s < todo.length; ) {
    const batch = [];
    let tokens = 0;
    while (s < todo.length && batch.length < Math.min(100, textsPerMinute)) {
      const t = estimateTokens(inputs[todo[s]].title + inputs[todo[s]].text);
      if (batch.length && tokens + t > tokenBudget) break;
      batch.push(todo[s++]);
      tokens += t;
    }
    const t0 = Date.now();
    const out = await embed(batch.map(i => inputs[i]), { model, dims, task: 'document' });
    batch.forEach((idx, j) => (vectors[idx] = out[j]));
    done += batch.length;
    batchNo++;
    if (batchNo % 5 === 0 || s >= todo.length) {
      saveCache(tag, hashes.filter((h, i) => vectors[i]), vectors.filter(Boolean));
    }
    console.log(`  ${tag}: ${done}/${todo.length} (batch of ${batch.length}, ~${tokens} tokens, ${((Date.now() - started) / 60000).toFixed(1)} min)`);
    // Wait long enough that this batch's share of the per-minute quota has refilled.
    const share = Math.max(batch.length / textsPerMinute, tokens / tokensPerMinute);
    if (s < todo.length) await new Promise(r => setTimeout(r, Math.max(0, 61000 * share - (Date.now() - t0))));
  }
  saveCache(tag, hashes, vectors);
  save(path.join(INDEX, `vectors.${tag}.i8`), vectors);
  return tag;
}

function writeCrossref(chunks) {
  const map = buildCrossref(chunks);
  fs.writeFileSync(path.join(INDEX, 'crossref.json'), JSON.stringify(map));
  console.log(`crossref: ${Object.keys(map).length} provisions linked to an old/new-code counterpart`);
}

(async () => {
  fs.mkdirSync(INDEX, { recursive: true });
  if (args.includes('--skip-parse') || args.includes('--crossref-only')) {
    // Reuse the existing chunks.json (e.g. embed a second model in a parallel process).
    const chunks = JSON.parse(fs.readFileSync(path.join(INDEX, 'chunks.json'), 'utf8'));
    if (args.includes('--crossref-only')) return writeCrossref(chunks);
    for (const model of models) await embedCorpus(chunks, model);
    return;
  }
  const { chunks, report } = await parseCorpus();
  fs.writeFileSync(path.join(INDEX, 'chunks.json'), JSON.stringify(chunks));
  writeCrossref(chunks);
  const corpusHash = sha(chunks.map(c => c.id + c.text).join('\n'));
  console.log(`${chunks.length} chunks from ${report.length} documents`);
  const meta = { builtAt: new Date().toISOString(), corpusHash, documents: report, chunkCount: chunks.length, embeddings: [] };
  if (!args.includes('--parse-only')) {
    for (const model of models) meta.embeddings.push({ model, dims, file: `vectors.${await embedCorpus(chunks, model)}.i8` });
  }
  const metaFile = path.join(INDEX, 'meta.json');
  if (args.includes('--parse-only') && fs.existsSync(metaFile)) meta.embeddings = JSON.parse(fs.readFileSync(metaFile, 'utf8')).embeddings || [];
  fs.writeFileSync(metaFile, JSON.stringify(meta, null, 2));
})().catch(err => {
  console.error(err);
  process.exit(1);
});
