// Hybrid retrieval: BM25 + dense vectors fused with Reciprocal Rank Fusion, with
// explicit citations ("Section 302 IPC") routed straight to the cited provision and
// its old/new-code counterpart (IPC 302 <-> BNS 103).
const fs = require('fs');
const path = require('path');
const config = require('./config');
const { BM25 } = require('./bm25');
const { VectorStore } = require('./vectorStore');
const { CitationDetector } = require('./citations');
const { contextualText } = require('./ingest/chunker');
const { embedQuery, modelTag } = require('./embedder');

// Reciprocal Rank Fusion; `weights` (default 1 each) scale each ranking's contribution.
function rrf(rankings, k, weights = []) {
  const scores = new Map();
  rankings.forEach((list, r) => {
    const w = weights[r] ?? 1;
    list.forEach((hit, rank) => scores.set(hit.index, (scores.get(hit.index) || 0) + w / (k + rank + 1)));
  });
  return [...scores.entries()].map(([index, score]) => ({ index, score })).sort((a, b) => b.score - a.score);
}

class Retriever {
  constructor({ chunks, manifest, store, crossref = {}, embedding = config.embedding, headingBoost = config.retrieval.headingBoost }) {
    this.chunks = chunks;
    this.manifest = manifest;
    this.docs = new Map(manifest.documents.map(d => [d.id, d]));
    this.store = store;
    this.embedding = embedding;
    this.crossref = crossref;
    // A provision's heading is its densest description; counting it twice in BM25 lets
    // "punishment for murder" match the section titled exactly that.
    this.bm25 = new BM25(chunks.map(c => (headingBoost ? `${c.heading}\n` : '') + contextualText(c)));
    this.citations = new CitationDetector(manifest.documents);
    this.byProvision = new Map();
    chunks.forEach((c, i) => {
      if (!this.byProvision.has(c.provision)) this.byProvision.set(c.provision, []);
      this.byProvision.get(c.provision).push(i);
    });
  }

  static load({ model = config.embedding.model, dims = config.embedding.dims } = {}) {
    const dir = config.paths.index;
    const chunks = JSON.parse(fs.readFileSync(path.join(dir, 'chunks.json'), 'utf8'));
    const manifest = JSON.parse(fs.readFileSync(path.join(config.paths.docs, 'manifest.json'), 'utf8'));
    const vectorFile = path.join(dir, `vectors.${modelTag(model, dims)}.i8`);
    const store = fs.existsSync(vectorFile) ? VectorStore.load(vectorFile) : null;
    if (store && store.count !== chunks.length) throw new Error(`${vectorFile} does not match chunks.json; run npm run rag:build`);
    const crossrefFile = path.join(dir, 'crossref.json');
    const crossref = fs.existsSync(crossrefFile) ? JSON.parse(fs.readFileSync(crossrefFile, 'utf8')) : {};
    return new Retriever({ chunks, manifest, store, crossref, embedding: { model, dims } });
  }

  /**
   * @param {string} query
   * @param {object} [opts]
   * @param {'hybrid'|'bm25'|'dense'} [opts.mode]
   * @param {boolean} [opts.citations]  route explicit citations to their provisions
   * @param {Float32Array} [opts.queryVector]  precomputed query embedding
   * @param {(query: string, hits: object[]) => Promise<object[]>} [opts.rerank]
   * @returns {Promise<{hits: object[], cited: object[], timings: object}>}
   */
  async search(query, opts = {}) {
    const {
      mode = 'hybrid',
      citations = true,
      topK = config.retrieval.topK,
      candidates = config.retrieval.candidates,
      actScope = config.retrieval.actScope,
      weights = config.retrieval.weights
    } = opts;
    const t0 = Date.now();
    const timings = {};
    const rankings = [];
    const rankWeights = [];

    // "...under the RTI Act": also rank within the named Act(s) only.
    const named = actScope ? [...new Set(this.citations.actMentions(query).map(m => m.doc.id))] : [];
    const inNamed = named.length && named.length <= 3 ? i => named.includes(this.chunks[i].docId) : null;

    if (mode !== 'dense') {
      rankings.push(this.bm25.search(query, candidates));
      rankWeights.push(weights.bm25);
      if (inNamed) {
        rankings.push(this.bm25.search(query, candidates, inNamed));
        rankWeights.push(weights.bm25);
      }
      timings.bm25Ms = Date.now() - t0;
    }
    if (mode !== 'bm25' && this.store) {
      const t1 = Date.now();
      const qv = opts.queryVector || (await embedQuery(query, this.embedding));
      timings.embedMs = Date.now() - t1;
      const t2 = Date.now();
      rankings.push(this.store.search(qv, candidates));
      rankWeights.push(weights.dense);
      if (inNamed) {
        rankings.push(this.store.search(qv, candidates, inNamed));
        rankWeights.push(weights.dense);
      }
      timings.denseMs = Date.now() - t2;
    }
    let fused = rankings.length === 1 ? rankings[0] : rrf(rankings, config.retrieval.rrfK, rankWeights);

    // Explicit citations (and their old/new-code counterparts) go first.
    let cited = [];
    if (citations) {
      for (const c of this.citations.detect(query)) {
        if (this.byProvision.has(c.provision)) cited.push({ ...c, via: 'citation' });
        for (const twin of this.crossref[c.provision] || []) {
          if (this.byProvision.has(twin)) cited.push({ provision: twin, via: `counterpart of ${c.provision}` });
        }
      }
      cited = cited.filter((c, i) => cited.findIndex(x => x.provision === c.provision) === i);
      const pinned = cited.flatMap(c => this.byProvision.get(c.provision).slice(0, config.retrieval.maxPartsPerProvision));
      const pinnedSet = new Set(pinned);
      fused = [...pinned.map(index => ({ index, score: Infinity })), ...fused.filter(h => !pinnedSet.has(h.index))];
    }

    // At most N parts of one provision, so one long section cannot crowd out the rest.
    const perProvision = new Map();
    let hits = [];
    for (const h of fused) {
      const prov = this.chunks[h.index].provision;
      const n = perProvision.get(prov) || 0;
      if (n >= config.retrieval.maxPartsPerProvision) continue;
      perProvision.set(prov, n + 1);
      hits.push({ ...h, chunk: this.chunks[h.index] });
      if (hits.length >= (opts.rerank ? Math.max(topK * 2, 20) : topK)) break;
    }

    // A retrieved IPC/CrPC/Evidence Act provision brings its BNS/BNSS/BSA counterpart along
    // (inserted right after it), so the model always sees the law in force today.
    const counterparts = opts.counterparts ?? config.retrieval.counterparts;
    if (counterparts && !opts.rerank) {
      const have = new Set(hits.map(h => h.chunk.provision));
      const out = [];
      for (const h of hits) {
        out.push(h);
        const fromOld = h.chunk.status === 'repealed';
        if (!fromOld && counterparts !== 'both') continue;
        for (const twin of this.crossref[h.chunk.provision] || []) {
          if (have.has(twin) || !this.byProvision.has(twin)) continue;
          have.add(twin);
          const index = this.byProvision.get(twin)[0];
          out.push({ index, score: h.score, chunk: this.chunks[index], via: 'counterpart' });
        }
      }
      hits = out.slice(0, topK);
    }
    if (opts.rerank) {
      const t3 = Date.now();
      const pinnedCount = hits.filter(h => h.score === Infinity).length;
      const rest = await opts.rerank(query, hits.slice(pinnedCount));
      hits = [...hits.slice(0, pinnedCount), ...rest].slice(0, topK);
      timings.rerankMs = Date.now() - t3;
    }
    timings.totalMs = Date.now() - t0;
    return { hits, cited, timings };
  }
}

module.exports = { Retriever, rrf };
