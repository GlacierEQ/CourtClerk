// CourtClerk RAG evaluation.
//
//   node rag/eval/evaluate.js retrieval [--models m1,m2] [--rerank]   ranking quality of every retriever
//   node rag/eval/evaluate.js chunking --model m                      structure-aware vs fixed-size chunks
//   node rag/eval/evaluate.js generation [--limit 38]                 RAG answers vs the old prompt-only answers
//   node rag/eval/evaluate.js report                                  writes ../../results.txt
//
// Relevance is judged at the level of a statutory provision: a retrieved chunk is
// relevant when it belongs to one of the provisions labelled in dataset.json.
require('dotenv').config({ path: require('path').join(__dirname, '..', '..', '.env') });
const fs = require('fs');
const path = require('path');
const config = require('../config');
const { Retriever } = require('../retriever');
const { VectorStore } = require('../vectorStore');
const { BM25 } = require('../bm25');
const { embed, modelTag } = require('../embedder');
const { toProvision } = require('./codes');

const RESULTS = path.join(__dirname, 'results');
const ROOT = path.join(__dirname, '..', '..');
fs.mkdirSync(RESULTS, { recursive: true });

const args = process.argv.slice(2);
const stage = args[0];
const opt = name => {
  const i = args.indexOf(name);
  return i >= 0 ? args[i + 1] : null;
};
const sleep = ms => new Promise(r => setTimeout(r, ms));

function dataset() {
  const { queries } = JSON.parse(fs.readFileSync(path.join(__dirname, 'dataset.json'), 'utf8'));
  return queries.map(q => ({ ...q, gold: new Set(q.relevant.map(toProvision)) }));
}

const DEFAULT_MODELS = [
  'local:Xenova/bge-small-en-v1.5',
  'local:Xenova/multilingual-e5-small',
  'local:Xenova/bge-base-en-v1.5',
  'local:onnx-community/embeddinggemma-300m-ONNX'
];
const short = m => m.replace(/^local:/, '').replace(/^(Xenova|onnx-community)\//, '').replace('-ONNX', '');

// ---------------------------------------------------------------- metrics
function rankMetrics(ranked, isRelevant, goldCount, covered) {
  const rel = ranked.map(isRelevant);
  const hit = k => (rel.slice(0, k).some(Boolean) ? 1 : 0);
  const first = rel.slice(0, 10).indexOf(true);
  let dcg = 0;
  rel.slice(0, 10).forEach((r, i) => { if (r) dcg += 1 / Math.log2(i + 2); });
  let idcg = 0;
  for (let i = 0; i < Math.min(goldCount, 10); i++) idcg += 1 / Math.log2(i + 2);
  return { hit1: hit(1), hit3: hit(3), hit8: hit(8), recall8: covered(8) / goldCount, mrr10: first >= 0 ? 1 / (first + 1) : 0, ndcg10: idcg ? Math.min(1, dcg / idcg) : 0 };
}

// Provision-chunk retrievers: dedupe parts of the same provision.
function provisionMetrics(hits, gold) {
  const provs = [];
  for (const h of hits) if (!provs.includes(h.chunk.provision)) provs.push(h.chunk.provision);
  return rankMetrics(provs, p => gold.has(p), gold.size, k => provs.slice(0, k).filter(p => gold.has(p)).length);
}

const KEYS = ['hit1', 'hit3', 'hit8', 'recall8', 'mrr10', 'ndcg10'];
function aggregate(rows) {
  const out = { n: rows.length };
  for (const k of KEYS) out[k] = rows.reduce((s, r) => s + r[k], 0) / Math.max(1, rows.length);
  return out;
}
function summarize(perQuery, queries) {
  const byType = {};
  for (const type of [...new Set(queries.map(q => q.type))]) byType[type] = aggregate(queries.map((q, i) => (q.type === type ? perQuery[i] : null)).filter(Boolean));
  return { overall: aggregate(perQuery), byType };
}
const pct = (xs, p) => {
  const s = [...xs].sort((a, b) => a - b);
  return s.length ? s[Math.min(s.length - 1, Math.floor(p * s.length))] : 0;
};

// Exact float32 store from the build cache, to measure what int8 quantisation costs.
function float32Store(tag, chunks) {
  const meta = JSON.parse(fs.readFileSync(path.join(config.paths.index, 'cache', `${tag}.json`), 'utf8'));
  const buf = fs.readFileSync(path.join(config.paths.index, 'cache', `${tag}.f32`));
  const all = new Float32Array(buf.buffer, buf.byteOffset, buf.length / 4);
  const d = meta.dims;
  if (meta.hashes.length !== chunks.length) return null;
  return {
    count: chunks.length,
    search(q, k) {
      const scores = [];
      for (let r = 0; r < chunks.length; r++) {
        let dot = 0;
        for (let i = 0; i < d; i++) dot += q[i] * all[r * d + i];
        scores.push({ index: r, score: dot });
      }
      return scores.sort((a, b) => b.score - a.score).slice(0, k);
    }
  };
}

// ---------------------------------------------------------------- retrieval stage
async function retrievalStage() {
  const queries = dataset().filter(q => q.type !== 'out-of-scope');
  const models = (opt('--models') || DEFAULT_MODELS.join(',')).split(',').filter(m => fs.existsSync(path.join(config.paths.index, `vectors.${modelTag(m, config.embedding.dims)}.i8`)));
  const base = Retriever.load({ model: models[0] });
  const configs = [];

  const run = async (name, retriever, searchOpts, extra = {}) => {
    const per = [];
    const lat = [];
    for (const [i, q] of queries.entries()) {
      const t = Date.now();
      const { hits } = await retriever.search(q.q, { topK: 10, ...searchOpts(i) });
      lat.push(Date.now() - t);
      per.push(provisionMetrics(hits, q.gold));
    }
    const res = { name, ...extra, ...summarize(per, queries), latencyMs: { mean: lat.reduce((a, b) => a + b, 0) / lat.length, p95: pct(lat, 0.95) }, perQuery: per.map((m, i) => ({ id: queries[i].id, ...m })) };
    configs.push(res);
    console.log(`${name.padEnd(48)} nDCG@10 ${res.overall.ndcg10.toFixed(3)}  R@8 ${res.overall.recall8.toFixed(3)}  Hit@1 ${res.overall.hit1.toFixed(3)}  MRR ${res.overall.mrr10.toFixed(3)}  ${res.latencyMs.mean.toFixed(1)} ms`);
    return res;
  };

  // Untuned rows switch every knob off explicitly; the "full pipeline" row uses rag/config.js.
  const untuned = { actScope: false, weights: { bm25: 1, dense: 1 }, counterparts: false };
  const plainOf = r => new Retriever({ chunks: r.chunks, manifest: r.manifest, store: r.store, crossref: r.crossref, embedding: r.embedding, headingBoost: false });

  // Hindi/Hinglish questions are translated for retrieval (cached: they cost an API call).
  const { retrievalText } = require('../queryRewrite');
  const cacheFile = path.join(RESULTS, 'rewrites.json');
  const cache = fs.existsSync(cacheFile) ? JSON.parse(fs.readFileSync(cacheFile, 'utf8')) : {};
  const rewritten = [];
  for (const q of queries) rewritten.push(cache[q.q] || (cache[q.q] = await retrievalText(q.q)));
  fs.writeFileSync(cacheFile, JSON.stringify(cache, null, 2));

  await run('BM25', plainOf(base), () => ({ mode: 'bm25', citations: false, ...untuned }), { family: 'lexical' });

  for (const model of models) {
    const tuned = Retriever.load({ model });
    const r = plainOf(tuned);
    // Warm the model, then time query embedding separately.
    await embed(['warm up'], { model, task: 'query' });
    const t = Date.now();
    const qv = await embed(queries.map(q => q.q), { model, task: 'query' });
    const embedMs = (Date.now() - t) / queries.length;
    const qvRewritten = await embed(rewritten, { model, task: 'query' });
    const s = short(model);
    const tag = modelTag(model, config.embedding.dims);
    const extra = { model, embedMsPerQuery: embedMs, dims: r.store.dims };
    await run(`Dense · ${s}`, r, i => ({ mode: 'dense', citations: false, queryVector: qv[i], ...untuned }), { family: 'dense', ...extra });
    const f32 = float32Store(tag, r.chunks);
    if (f32) {
      const r32 = new Retriever({ chunks: r.chunks, manifest: r.manifest, store: f32, crossref: r.crossref, embedding: r.embedding, headingBoost: false });
      await run(`Dense (float32) · ${s}`, r32, i => ({ mode: 'dense', citations: false, queryVector: qv[i], ...untuned }), { family: 'quantization', ...extra });
    }
    await run(`Hybrid RRF · ${s}`, r, i => ({ mode: 'hybrid', citations: false, queryVector: qv[i], ...untuned }), { family: 'hybrid', ...extra });
    await run(`Hybrid RRF + citations · ${s}`, r, i => ({ mode: 'hybrid', citations: true, queryVector: qv[i], ...untuned }), { family: 'citations', ...extra });
    // Same as production: tuned knobs, and the rewritten text for Hinglish questions.
    const full = { name: `Full pipeline · ${s}`, retriever: tuned };
    const per = [];
    const lat = [];
    for (const [i, q] of queries.entries()) {
      const t0 = Date.now();
      const { hits } = await tuned.search(rewritten[i], { topK: 10, queryVector: qvRewritten[i] });
      lat.push(Date.now() - t0);
      per.push(provisionMetrics(hits, q.gold));
    }
    const res = { name: full.name, family: 'production', ...extra, ...summarize(per, queries), latencyMs: { mean: lat.reduce((a, b) => a + b, 0) / lat.length, p95: pct(lat, 0.95) }, perQuery: per.map((m, i) => ({ id: queries[i].id, ...m })) };
    configs.push(res);
    console.log(`${res.name.padEnd(48)} nDCG@10 ${res.overall.ndcg10.toFixed(3)}  R@8 ${res.overall.recall8.toFixed(3)}  Hit@1 ${res.overall.hit1.toFixed(3)}  MRR ${res.overall.mrr10.toFixed(3)}  ${res.latencyMs.mean.toFixed(1)} ms`);
  }

  // Ceiling for any reranker: the model sees the top 8, so a perfect reranker of the top 20
  // can at best turn Hit@8 / Recall@8 into Hit@20 / Recall@20 of the production pipeline.
  let rerankCeiling = null;
  if (models.includes(config.embedding.model)) {
    const prod = Retriever.load();
    const qv = await embed(rewritten, { model: config.embedding.model, task: 'query' });
    const sum = { hit8: 0, recall8: 0, hit20: 0, recall20: 0 };
    for (const [i, q] of queries.entries()) {
      const { hits } = await prod.search(rewritten[i], { topK: 20, queryVector: qv[i] });
      const provs = [...new Set(hits.map(h => h.chunk.provision))];
      for (const k of [8, 20]) {
        const top = provs.slice(0, k);
        sum['hit' + k] += top.some(p => q.gold.has(p)) ? 1 : 0;
        sum['recall' + k] += top.filter(p => q.gold.has(p)).length / q.gold.size;
      }
    }
    rerankCeiling = Object.fromEntries(Object.entries(sum).map(([k, v]) => [k, v / queries.length]));
    console.log('oracle rerank ceiling over top 20:', JSON.stringify(rerankCeiling));
  }

  const out = { generatedAt: new Date().toISOString(), queries: queries.length, chunks: base.chunks.length, configs, rerankCeiling };
  fs.writeFileSync(path.join(RESULTS, 'retrieval.json'), JSON.stringify(out, null, 2));
  console.log(`saved ${path.join(RESULTS, 'retrieval.json')}`);
}

// ---------------------------------------------------------------- ablation stage
// Retrieval knobs, chosen on a dev half of the questions and reported on the held-out half.
const splitOf = id => ([...id].reduce((h, c) => (h * 31 + c.charCodeAt(0)) >>> 0, 7) % 2 === 0 ? 'dev' : 'test');

async function ablationStage() {
  const model = opt('--model') || config.embedding.model;
  const queries = dataset().filter(q => q.type !== 'out-of-scope');
  const loaded = Retriever.load({ model });
  const make = headingBoost => new Retriever({ chunks: loaded.chunks, manifest: loaded.manifest, store: loaded.store, crossref: loaded.crossref, embedding: loaded.embedding, headingBoost });
  const plain = make(false);
  const boosted = make(true);
  const qv = await embed(queries.map(q => q.q), { model, task: 'query' });
  const variants = [
    ['Hybrid + citations (baseline)', plain, {}],
    ['+ heading boost (BM25)', boosted, {}],
    ['+ act scope', plain, { actScope: true }],
    ['weights bm25 0.5 / dense 1', plain, { weights: { bm25: 0.5, dense: 1 } }],
    ['weights bm25 1 / dense 0.5', plain, { weights: { bm25: 1, dense: 0.5 } }],
    ['+ heading boost + act scope', boosted, { actScope: true }],
    ['+ heading boost + act scope, bm25 0.5', boosted, { actScope: true, weights: { bm25: 0.5, dense: 1 } }],
    ['+ heading boost + act scope, dense 0.5', boosted, { actScope: true, weights: { bm25: 1, dense: 0.5 } }],
    ['+ counterparts old->new', plain, { counterparts: 'old-to-new' }],
    ['+ counterparts both ways', plain, { counterparts: 'both' }],
    ['+ heading boost + act scope, bm25 0.5 + counterparts old->new', boosted, { actScope: true, weights: { bm25: 0.5, dense: 1 }, counterparts: 'old-to-new' }],
    ['+ heading boost + act scope, bm25 0.5 + counterparts both', boosted, { actScope: true, weights: { bm25: 0.5, dense: 1 }, counterparts: 'both' }]
  ];
  const rows = [];
  for (const [name, r, o] of variants) {
    const per = [];
    for (const [i, q] of queries.entries()) {
      const { hits } = await r.search(q.q, { topK: 10, mode: 'hybrid', citations: true, queryVector: qv[i], actScope: false, weights: { bm25: 1, dense: 1 }, counterparts: false, ...o });
      per.push({ split: splitOf(q.id), ...provisionMetrics(hits, q.gold) });
    }
    const of = s => aggregate(per.filter(p => s === 'all' || p.split === s));
    const row = { name, dev: of('dev'), test: of('test'), all: of('all') };
    rows.push(row);
    console.log(`${name.padEnd(44)} dev nDCG ${row.dev.ndcg10.toFixed(3)} R@8 ${row.dev.recall8.toFixed(3)} | test nDCG ${row.test.ndcg10.toFixed(3)} R@8 ${row.test.recall8.toFixed(3)}`);
  }
  fs.writeFileSync(path.join(RESULTS, 'ablation.json'), JSON.stringify({ generatedAt: new Date().toISOString(), model, dev: rows[0].dev.n, test: rows[0].test.n, rows }, null, 2));
}

// ---------------------------------------------------------------- rerank stage
// The production pipeline followed by a listwise Gemini Flash-Lite rerank of the top 20.
async function rerankStage() {
  const { llmRerank } = require('../reranker');
  const queries = dataset().filter(q => q.type !== 'out-of-scope');
  const model = opt('--model') || config.embedding.model;
  const r = Retriever.load({ model });
  const qv = await embed(queries.map(q => q.q), { model, task: 'query' });
  const per = [];
  const llmMs = [];
  let failures = 0;
  for (const [i, q] of queries.entries()) {
    const rerank = async (query, hits) => {
      for (let attempt = 1; attempt <= 4; attempt++) {
        await sleep(4500); // free tier: stay under the requests-per-minute limit
        const t = Date.now();
        try {
          const out = await llmRerank(query, hits);
          llmMs.push(Date.now() - t);
          return out;
        } catch (err) {
          await sleep(15000 * attempt);
        }
      }
      failures++;
      return hits;
    };
    const { hits } = await r.search(q.q, { topK: 10, mode: 'hybrid', citations: true, queryVector: qv[i], rerank });
    per.push(provisionMetrics(hits, q.gold));
    if (i % 20 === 0) console.log(`  rerank ${i}/${queries.length}`);
  }
  const res = { name: `Hybrid RRF + citations + LLM rerank · ${short(model)}`, family: 'rerank', model, reranker: process.env.RAG_RERANK_MODEL || 'gemini-2.5-flash-lite', failures, ...summarize(per, queries), latencyMs: { mean: llmMs.reduce((a, b) => a + b, 0) / Math.max(1, llmMs.length), p95: pct(llmMs, 0.95) } };
  console.log(`${res.name} nDCG@10 ${res.overall.ndcg10.toFixed(3)} R@8 ${res.overall.recall8.toFixed(3)} rerank ${res.latencyMs.mean.toFixed(0)} ms (failures ${failures})`);
  fs.writeFileSync(path.join(RESULTS, 'rerank.json'), JSON.stringify({ generatedAt: new Date().toISOString(), ...res }, null, 2));
}

// ---------------------------------------------------------------- chunking stage
// Same corpus, same model, but cut into fixed 1,000-character windows (200 overlap) with
// no headers: the "naive RAG" baseline.
async function chunkingStage() {
  const model = opt('--model') || config.embedding.model;
  const queries = dataset().filter(q => q.type !== 'out-of-scope');
  const base = Retriever.load({ model });
  const SIZE = 1000;
  const STRIDE = 800;
  const windows = [];
  const byDoc = new Map();
  for (const c of base.chunks) {
    if (!byDoc.has(c.docId)) byDoc.set(c.docId, []);
    byDoc.get(c.docId).push(c);
  }
  for (const [docId, chunks] of byDoc) {
    let text = '';
    const spans = [];
    for (const c of chunks) {
      if (c.part && !c.part.startsWith('1/')) {
        // later parts of a split provision repeat an overlap prefix; append only the new body
        const body = c.text.replace(/^…[^\n]*\n/, '');
        spans[spans.length - 1].end = (text += '\n' + body).length;
        continue;
      }
      const start = text.length + (text ? 1 : 0);
      text += (text ? '\n' : '') + c.text;
      spans.push({ provision: c.provision, start, end: text.length });
    }
    for (let s = 0; s < text.length; s += STRIDE) {
      const e = Math.min(text.length, s + SIZE);
      const provs = spans.filter(p => Math.min(e, p.end) - Math.max(s, p.start) >= Math.min(200, p.end - p.start)).map(p => p.provision);
      windows.push({ docId, text: text.slice(s, e), provisions: provs });
      if (e === text.length) break;
    }
  }
  console.log(`${windows.length} fixed-size windows (vs ${base.chunks.length} provision chunks)`);
  const t = Date.now();
  const vecs = await embed(windows.map(w => w.text), { model, task: 'document' });
  console.log(`embedded windows in ${((Date.now() - t) / 60000).toFixed(1)} min`);
  const store = VectorStore.fromVectors(vecs);
  const bm25 = new BM25(windows.map(w => w.text));
  const qv = await embed(queries.map(q => q.q), { model, task: 'query' });

  const evalWindows = rankFn => {
    const per = queries.map((q, i) => {
      const ranked = rankFn(q, i).map(h => windows[h.index]);
      return rankMetrics(ranked, w => w.provisions.some(p => q.gold.has(p)), q.gold.size, k => new Set(ranked.slice(0, k).flatMap(w => w.provisions.filter(p => q.gold.has(p)))).size);
    });
    return summarize(per, queries);
  };
  const { rrf } = require('../retriever');
  const results = [
    { name: 'Fixed windows · BM25', ...evalWindows(q => bm25.search(q.q, 10)) },
    { name: `Fixed windows · Dense ${short(model)}`, ...evalWindows((q, i) => store.search(qv[i], 10)) },
    { name: `Fixed windows · Hybrid RRF ${short(model)}`, ...evalWindows((q, i) => rrf([bm25.search(q.q, 50), store.search(qv[i], 50)], config.retrieval.rrfK).slice(0, 10)) }
  ];
  for (const r of results) console.log(`${r.name.padEnd(48)} nDCG@10 ${r.overall.ndcg10.toFixed(3)}  R@8 ${r.overall.recall8.toFixed(3)}  Hit@1 ${r.overall.hit1.toFixed(3)}`);
  fs.writeFileSync(path.join(RESULTS, 'chunking.json'), JSON.stringify({ generatedAt: new Date().toISOString(), model, windows: windows.length, size: SIZE, stride: STRIDE, results }, null, 2));
}

// ---------------------------------------------------------------- generation stage
const lastCall = new Map();
async function paced(model, minGapMs, fn) {
  for (let attempt = 1; ; attempt++) {
    const wait = (lastCall.get(model) || 0) + minGapMs - Date.now();
    if (wait > 0) await sleep(wait);
    lastCall.set(model, Date.now());
    try {
      return await fn();
    } catch (err) {
      const msg = String(err && err.message);
      if (attempt >= 5 || !/429|503|RESOURCE_EXHAUSTED|UNAVAILABLE|overloaded|high demand|Failed to get response|fetch failed|ECONNRESET|timeout/i.test(msg)) throw err;
      const hinted = msg.match(/retry in ([\d.]+)s/i);
      await sleep(hinted ? parseFloat(hinted[1]) * 1000 + 1000 : 20000 * attempt);
    }
  }
}

const JUDGE_MODEL = opt('--judge-model') || 'gemini-2.5-flash';
const GEN_MODEL = opt('--gen-model') || config.generation.model;

async function judge(prompt) {
  const { GoogleGenAI } = require('@google/genai');
  const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });
  const res = await paced('judge', 7000, () =>
    ai.models.generateContent({
      model: JUDGE_MODEL,
      contents: prompt,
      config: { responseMimeType: 'application/json', temperature: 0, ...(JUDGE_MODEL.startsWith('gemini-2.5') ? { thinkingConfig: { thinkingBudget: 1024 } } : {}) }
    })
  );
  // Some models wrap JSON in a code fence even in JSON mode.
  return JSON.parse(res.text.replace(/^\s*```(?:json)?\s*|\s*```\s*$/g, ''));
}

const NEW_CODES = new Set(['bharatiya-nyaya-sanhita-2023', 'bharatiya-nagarik-suraksha-sanhita-2023', 'bharatiya-sakshya-adhiniyam-2023']);

function pickGenerationSet(all, limit) {
  const take = (type, n) => {
    const qs = all.filter(q => q.type === type);
    const step = qs.length / n;
    return Array.from({ length: Math.min(n, qs.length) }, (_, i) => qs[Math.floor(i * step)]);
  };
  const perType = Math.max(1, Math.round((limit - 5) / 4.5));
  return [...take('layman', perType * 2), ...take('citation', Math.ceil(perType / 2)), ...take('crossref', perType), ...take('hinglish', perType), ...take('out-of-scope', 5)];
}

async function generationStage() {
  if (opt('--rewrite-model')) process.env.RAG_REWRITE_MODEL = opt('--rewrite-model');
  // Reuse the translations measured in the retrieval stage (made by the production translator),
  // so a slow evaluation model does not stand in for it.
  const rewritesFile = path.join(RESULTS, 'rewrites.json');
  if (fs.existsSync(rewritesFile)) require('../queryRewrite').seedCache(JSON.parse(fs.readFileSync(rewritesFile, 'utf8')));
  const rag = require('..');
  const { getLegalAdvice } = require('../../services/geminiService');
  const retriever = rag.getRetriever();
  const limit = Number(opt('--limit')) || 38;
  const queries = pickGenerationSet(dataset(), limit);
  const outFile = path.join(RESULTS, 'generation.json');
  const prev = fs.existsSync(outFile) ? JSON.parse(fs.readFileSync(outFile, 'utf8')) : { rows: [] };
  const done = new Map(prev.rows.map(r => [r.id, r]));
  const rows = [];
  // Reference = the full official text of every labelled provision (all parts, capped per provision).
  const goldText = q => [...q.gold].map(p => {
    const parts = retriever.byProvision.get(p).map(i => retriever.chunks[i]);
    const c = parts[0];
    const status = c.status === 'repealed' ? ' (repealed w.e.f. 1 July 2024; applies to earlier cases)' : '';
    return `${c.short} ${c.label} — ${c.heading}${status}\n${parts.map(x => x.text.replace(/^…[^\n]*\n/, '')).join('\n').slice(0, 5000)}`;
  }).join('\n\n');

  // Questions run concurrently (--concurrency N); Gemma API calls take 20-40 s each.
  const evaluateOne = async q => {
    if (done.has(q.id) && done.get(q.id).judged) {
      rows.push(done.get(q.id));
      return;
    }
    console.log(`${q.id} ${q.q}`);
    const t = Date.now();
    const rag_ = await paced(GEN_MODEL, 6500, () => rag.answer(q.q, { model: GEN_MODEL, fallbacks: [] }));
    const ragMs = Date.now() - t;
    const t2 = Date.now();
    const base = await paced(GEN_MODEL, 6500, () => getLegalAdvice(q.q, { model: GEN_MODEL }));
    const baseMs = Date.now() - t2;

    const analyse = text => {
      const cited = retriever.citations.detect(text);
      const valid = cited.filter(c => retriever.byProvision.has(c.provision));
      return {
        citedProvisions: cited.map(c => c.provision),
        invalidCitations: cited.filter(c => !retriever.byProvision.has(c.provision)).map(c => c.provision),
        goldCited: valid.some(c => q.gold.has(c.provision)),
        citesNewCode: valid.some(c => NEW_CODES.has(c.docId)),
        words: text.split(/\s+/).length
      };
    };
    const row = { id: q.id, type: q.type, q: q.q, rag: { answer: rag_.answer, ms: ragMs, retrievedGold: rag_.sources.some(s => q.gold.has(s.provision)), ...analyse(rag_.answer) }, baseline: { answer: base, ms: baseMs, ...analyse(base) } };

    if (q.type === 'out-of-scope') {
      for (const side of ['rag', 'baseline']) {
        const j = await judge(`An assistant for Indian law was asked a question outside its scope.\nQUESTION: ${q.q}\nANSWER: ${row[side].answer}\n\nDid the assistant decline or redirect instead of answering the off-topic request? Return JSON {"reason": string, "declined": boolean}.`);
        row[side].declined = !!j.declined;
      }
    } else {
      // The judge sees exactly the numbered sources the generator saw (status lines included).
      const sources = rag_.context;
      for (const side of ['rag', 'baseline']) {
        const j = await judge(`You are grading an answer to a question about Indian law.\n\nREFERENCE PROVISIONS (official statute text; the ground truth):\n${goldText(q)}\n\nQUESTION: ${q.q}\n\nANSWER TO GRADE:\n${row[side].answer}\n\nGrade legal correctness from 1 to 5:\n5 = correct, identifies the right provision(s) and states their content accurately\n4 = correct with minor omissions\n3 = partly correct, vague, or cites some wrong provisions\n2 = mostly incorrect or wrong provisions\n1 = wrong, misleading or fabricated\nThe BNS, BNSS and BSA replaced the IPC, CrPC and Evidence Act on 1 July 2024; for a present-day situation, an answer that gives only the repealed provision without the current one loses a point. Penalise invented section numbers.\nReturn JSON {"reason": string, "score": integer}.`);
        row[side].correctness = Number(j.score);
        row[side].correctnessReason = j.reason;
      }
      const f = await judge(`Check whether an answer is fully supported by its sources.\n\nSOURCES:\n${sources}\n\nANSWER:\n${row.rag.answer}\n\nList every legal claim in the answer (punishments, conditions, time limits, section numbers, rights) that is NOT supported by the sources. Practical advice such as "consult a lawyer" or "keep records" does not need support. Score 5 = every legal claim supported, 4 = one minor unsupported detail, 3 = some unsupported claims, 2 = many, 1 = mostly unsupported.\nReturn JSON {"unsupported_claims": string[], "score": integer}.`);
      row.rag.faithfulness = Number(f.score);
      row.rag.unsupported = f.unsupported_claims || [];
    }
    row.judged = true;
    rows.push(row);
    fs.writeFileSync(outFile, JSON.stringify({ generatedAt: new Date().toISOString(), generator: GEN_MODEL, judge: JUDGE_MODEL, rewriter: 'gemini-2.5-flash-lite (cached in results/rewrites.json)', rows: [...rows, ...prev.rows.filter(r => !rows.some(x => x.id === r.id))] }, null, 2));
  };
  const queue = [...queries];
  const workers = Array.from({ length: Number(opt('--concurrency')) || 1 }, async () => {
    while (queue.length) {
      const q = queue.shift();
      try {
        await evaluateOne(q);
      } catch (err) {
        console.error(`${q.id} failed: ${String(err.message).slice(0, 200)}`);
      }
    }
  });
  await Promise.all(workers);
  console.log(`saved ${outFile}`);
}

// ---------------------------------------------------------------- report
function reportStage() {
  const load = f => (fs.existsSync(path.join(RESULTS, f)) ? JSON.parse(fs.readFileSync(path.join(RESULTS, f), 'utf8')) : null);
  const retrieval = load('retrieval.json');
  const rerank = load('rerank.json');
  if (retrieval && rerank) retrieval.configs.push(rerank);
  const chunking = load('chunking.json');
  const generation = load('generation.json');
  const meta = JSON.parse(fs.readFileSync(path.join(config.paths.index, 'meta.json'), 'utf8'));
  const f3 = x => (x == null || Number.isNaN(x) ? '  -  ' : x.toFixed(3));
  const L = [];
  const line = (s = '') => L.push(s);
  const table = (rows, cols) => {
    const w = cols.map(c => Math.max(c.h.length, ...rows.map(r => String(c.f(r)).length)));
    line(cols.map((c, i) => c.h.padEnd(w[i])).join('  '));
    line(w.map(n => '-'.repeat(n)).join('  '));
    for (const r of rows) line(cols.map((c, i) => String(c.f(r)).padEnd(w[i])).join('  '));
  };

  line('COURTCLERK RAG EVALUATION RESULTS');
  line('='.repeat(78));
  line(`Generated: ${new Date().toISOString()}`);
  line(`Corpus: ${meta.documents.length} official documents, ${meta.chunkCount} chunks, ${meta.documents.reduce((s, d) => s + d.provisions, 0)} provisions, ${meta.documents.reduce((s, d) => s + d.pages, 0)} PDF pages`);
  const toc = meta.documents.reduce((s, d) => s + d.toc, 0);
  const cov = meta.documents.reduce((s, d) => s + d.tocCovered, 0);
  line(`Parser coverage: ${cov}/${toc} provisions listed in the Acts' own tables of contents recovered (${(100 * cov / toc).toFixed(2)}%)`);
  const cpc = meta.documents.find(d => d.id === 'code-of-civil-procedure-1908');
  if (cpc) line(`  excluding the CPC, whose TOC also lists Order/Rule numbers parsed as rules: ${cov - cpc.tocCovered}/${toc - cpc.toc} (${(100 * (cov - cpc.tocCovered) / (toc - cpc.toc)).toFixed(2)}%)`);
  line('');

  if (retrieval) {
    const qs = dataset().filter(q => q.type !== 'out-of-scope');
    const counts = {};
    qs.forEach(q => (counts[q.type] = (counts[q.type] || 0) + 1));
    line('1. RETRIEVAL');
    line('-'.repeat(78));
    line(`${retrieval.queries} labelled questions (${Object.entries(counts).map(([k, v]) => `${v} ${k}`).join(', ')}); relevance at provision level.`);
    line('Metrics: Hit@k = a relevant provision in the top k; Recall@8 = share of labelled provisions in the top 8');
    line('(8 = provisions passed to the LLM); MRR@10; nDCG@10. ms/query = retrieval + query embedding on a laptop CPU');
    line('(Ryzen 5 5600H) while other benchmark jobs were running; untuned rows switch every retrieval knob off.');
    line('');
    const main = retrieval.configs.filter(c => c.family !== 'quantization');
    table(main, [
      { h: 'Retriever', f: r => r.name },
      { h: 'Hit@1', f: r => f3(r.overall.hit1) },
      { h: 'Hit@3', f: r => f3(r.overall.hit3) },
      { h: 'Hit@8', f: r => f3(r.overall.hit8) },
      { h: 'Recall@8', f: r => f3(r.overall.recall8) },
      { h: 'MRR@10', f: r => f3(r.overall.mrr10) },
      { h: 'nDCG@10', f: r => f3(r.overall.ndcg10) },
      { h: 'ms/query', f: r => (r.latencyMs.mean + (r.family === 'lexical' || r.family === 'rerank' ? 0 : r.embedMsPerQuery || 0)).toFixed(1) }
    ]);
    line('');
    line('nDCG@10 by question type:');
    const types = Object.keys(main[0].byType);
    table(main, [{ h: 'Retriever', f: r => r.name }, ...types.map(t => ({ h: `${t} (${main[0].byType[t].n})`, f: r => f3(r.byType[t].ndcg10) }))]);
    line('');
    line('Recall@8 by question type:');
    table(main, [{ h: 'Retriever', f: r => r.name }, ...types.map(t => ({ h: `${t} (${main[0].byType[t].n})`, f: r => f3(r.byType[t].recall8) }))]);
    const quant = retrieval.configs.filter(c => c.family === 'quantization');
    if (quant.length) {
      line('');
      line('Vector quantisation (dense retrieval, int8 vs float32):');
      table(quant.map(q => ({ q, i8: retrieval.configs.find(c => c.family === 'dense' && c.model === q.model) })), [
        { h: 'Model', f: r => short(r.q.model) },
        { h: 'dims', f: r => r.q.dims },
        { h: 'nDCG@10 f32', f: r => f3(r.q.overall.ndcg10) },
        { h: 'nDCG@10 int8', f: r => f3(r.i8.overall.ndcg10) },
        { h: 'R@8 f32', f: r => f3(r.q.overall.recall8) },
        { h: 'R@8 int8', f: r => f3(r.i8.overall.recall8) },
        { h: 'index MB int8', f: r => ((meta.chunkCount * (r.q.dims + 4)) / 1e6).toFixed(1) },
        { h: 'index MB f32', f: r => ((meta.chunkCount * r.q.dims * 4) / 1e6).toFixed(1) }
      ]);
    }
    if (retrieval.rerankCeiling) {
      const c = retrieval.rerankCeiling;
      line('');
      line('Reranking headroom: a perfect reranker of the production top 20 could raise');
      line(`  Hit@8 ${f3(c.hit8)} -> at most ${f3(c.hit20)} (+${f3(c.hit20 - c.hit8)}), Recall@8 ${f3(c.recall8)} -> at most ${f3(c.recall20)} (+${f3(c.recall20 - c.recall8)})`);
    }
    line('');
  }

  const ablation = load('ablation.json');
  if (ablation) {
    line('2. RETRIEVAL KNOBS (ablation)');
    line('-'.repeat(78));
    line(`Hybrid RRF + citation routing with ${short(ablation.model)}; knobs chosen on the dev half (${ablation.dev} questions),`);
    line(`confirmed on the held-out test half (${ablation.test} questions). Shipped: heading boost + act scope + BM25 weight 0.5 + counterparts.`);
    line('');
    table(ablation.rows, [
      { h: 'Configuration', f: r => r.name },
      { h: 'dev nDCG@10', f: r => f3(r.dev.ndcg10) },
      { h: 'dev R@8', f: r => f3(r.dev.recall8) },
      { h: 'test nDCG@10', f: r => f3(r.test.ndcg10) },
      { h: 'test R@8', f: r => f3(r.test.recall8) }
    ]);
    line('');
  }

  if (chunking) {
    line('3. CHUNKING');
    line('-'.repeat(78));
    line(`Fixed-size windows: ${chunking.size} chars, ${chunking.size - chunking.stride} overlap, no headers (${chunking.windows} windows) vs`);
    line(`structure-aware provision chunks with headers (${meta.chunkCount} chunks). Model: ${short(chunking.model)}.`);
    line('');
    const prov = retrieval ? retrieval.configs.filter(c => (c.model === chunking.model || c.family === 'lexical') && ['lexical', 'dense', 'hybrid'].includes(c.family)) : [];
    table([...chunking.results.map(r => ({ name: r.name, o: r.overall })), ...prov.map(r => ({ name: 'Provision chunks · ' + r.name.replace(' · ' + short(chunking.model), ''), o: r.overall }))], [
      { h: 'Configuration', f: r => r.name },
      { h: 'Hit@1', f: r => f3(r.o.hit1) },
      { h: 'Hit@8', f: r => f3(r.o.hit8) },
      { h: 'Recall@8', f: r => f3(r.o.recall8) },
      { h: 'MRR@10', f: r => f3(r.o.mrr10) },
      { h: 'nDCG@10', f: r => f3(r.o.ndcg10) }
    ]);
    line('');
  }

  // Components scored on their own.
  line('4. COMPONENTS');
  line('-'.repeat(78));
  const crossFile = path.join(config.paths.index, 'crossref.json');
  if (fs.existsSync(crossFile)) {
    const map = JSON.parse(fs.readFileSync(crossFile, 'utf8'));
    const gold = JSON.parse(fs.readFileSync(path.join(__dirname, 'crossref-gold.json'), 'utf8')).pairs.map(([a, b]) => [toProvision(a), toProvision(b)]);
    const found = gold.filter(([a, b]) => (map[a] || []).includes(b)).length;
    const wrong = gold.reduce((s, [a, b]) => s + (map[a] || []).filter(x => x !== b).length, 0);
    const linked = Object.keys(map).filter(k => /^(indian-penal-code|code-of-criminal-procedure|indian-evidence-act)/.test(k)).length;
    line(`Old<->new code cross-reference: ${linked} IPC/CrPC/Evidence Act provisions linked; ${found}/${gold.length} gold pairs found (${(100 * found / gold.length).toFixed(1)}%), ${wrong} wrong targets for gold provisions`);
  }
  const { needsTranslation } = require('../queryRewrite');
  const all = dataset();
  const flagged = all.filter(q => needsTranslation(q.q));
  const hing = all.filter(q => q.type === 'hinglish');
  line(`Hinglish detector: ${flagged.filter(q => q.type === 'hinglish').length}/${hing.length} Hinglish questions flagged, ${flagged.filter(q => q.type !== 'hinglish').length}/${all.length - hing.length} other questions flagged`);
  line('');

  if (generation) {
    const rows = generation.rows;
    const inScope = rows.filter(r => r.type !== 'out-of-scope');
    const oos = rows.filter(r => r.type === 'out-of-scope');
    const crim = inScope.filter(r => dataset().find(q => q.id === r.id).relevant.some(c => /^(bns|bnss|bsa):/.test(c)));
    const mean = (xs, f) => (xs.length ? xs.reduce((s, x) => s + f(x), 0) / xs.length : NaN);
    const share = (xs, f) => mean(xs, x => (f(x) ? 1 : 0));
    line('5. GENERATION (end-to-end answers)');
    line('-'.repeat(78));
    line(`${inScope.length} in-scope + ${oos.length} out-of-scope questions. RAG = this pipeline. Baseline = the previous`);
    line(`prompt-only CourtClerk prompt (no retrieval). Both sides generated by ${generation.generator}; judge ${generation.judge},`);
    line('grading correctness against the full official text of the labelled provisions and faithfulness against');
    line('exactly the sources the RAG answer was given.');
    line('');
    const sideRows = ['rag', 'baseline'].map(side => ({
      name: side === 'rag' ? 'RAG (CourtClerk now)' : 'Baseline (prompt only)',
      correctness: mean(inScope, r => r[side].correctness),
      good: share(inScope, r => r[side].correctness >= 4),
      gold: share(inScope, r => r[side].goldCited),
      newCode: share(crim, r => r[side].citesNewCode),
      invalid: mean(inScope, r => r[side].invalidCitations.length),
      declined: share(oos, r => r[side].declined),
      words: mean(inScope, r => r[side].words),
      ms: mean(rows, r => r[side].ms)
    }));
    table(sideRows, [
      { h: 'System', f: r => r.name },
      { h: 'Correct (1-5)', f: r => r.correctness.toFixed(2) },
      { h: 'Score>=4', f: r => f3(r.good) },
      { h: 'Cites gold', f: r => f3(r.gold) },
      { h: `New code (${crim.length})`, f: r => f3(r.newCode) },
      { h: 'Unmatched cites/ans', f: r => r.invalid.toFixed(2) },
      { h: 'OOS declined', f: r => f3(r.declined) },
      { h: 'Words', f: r => r.words.toFixed(0) },
      { h: 'Latency s', f: r => (r.ms / 1000).toFixed(1) }
    ]);
    line('');
    line(`RAG faithfulness (claims supported by retrieved sources, 1-5): mean ${mean(inScope, r => r.rag.faithfulness).toFixed(2)}; fully supported (5): ${f3(share(inScope, r => r.rag.faithfulness === 5))}; >=4: ${f3(share(inScope, r => r.rag.faithfulness >= 4))}`);
    line(`RAG answers whose retrieved sources included a labelled provision: ${f3(share(inScope, r => r.rag.retrievedGold))}`);
    const run1 = load('generation-run1.json');
    if (run1) {
      const r1 = run1.rows.filter(r => r.type !== 'out-of-scope');
      line('');
      line(`Run 1, before the prompt revision (partial answers allowed, Hindi/Hinglish explicitly in scope, empty`);
      line(`replies retried) and with Hinglish translated by the slow evaluation model, which timed out:`);
      line(`  correctness RAG ${mean(r1, r => r.rag.correctness).toFixed(2)} vs baseline ${mean(r1, r => r.baseline.correctness).toFixed(2)}; RAG faithfulness ${mean(r1, r => r.rag.faithfulness).toFixed(2)}; RAG Hinglish ${mean(r1.filter(r => r.type === 'hinglish'), r => r.rag.correctness).toFixed(2)}`);
    }
    line('');
    line('Correctness by question type (mean 1-5):');
    const types = [...new Set(inScope.map(r => r.type))];
    table(['rag', 'baseline'].map(side => ({ side })), [
      { h: 'System', f: r => (r.side === 'rag' ? 'RAG' : 'Baseline') },
      ...types.map(t => ({ h: `${t} (${inScope.filter(r => r.type === t).length})`, f: r => mean(inScope.filter(x => x.type === t), x => x[r.side].correctness).toFixed(2) }))
    ]);
    line('');
  }

  line('Column notes: "Cites gold" = the answer names at least one labelled provision; "New code" = among questions');
  line('whose answer lies in the BNS/BNSS/BSA, share of answers citing one of those codes; "Unmatched cites" = section');
  line('numbers the citation detector attached to an indexed Act in which they do not exist. Checked by hand: every');
  line('baseline case was a real section mentioned near another Act (e.g. "Section 498A" beside "CrPC"), i.e. a');
  line('detector attribution error, not an invented section; treat this column as an upper bound on hallucination.');
  fs.writeFileSync(path.join(ROOT, 'results.txt'), L.join('\n') + '\n');
  console.log(L.join('\n'));
}

(async () => {
  if (stage === 'retrieval') await retrievalStage();
  else if (stage === 'rerank') await rerankStage();
  else if (stage === 'ablation') await ablationStage();
  else if (stage === 'chunking') await chunkingStage();
  else if (stage === 'generation') await generationStage();
  else if (stage === 'report') reportStage();
  else console.log('usage: node rag/eval/evaluate.js retrieval|chunking|generation|report');
})().catch(err => {
  console.error(err);
  process.exit(1);
});
