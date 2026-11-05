// Public entry point of the RAG pipeline used by the Express routes.
const { Retriever } = require('./retriever');
const { generate, sourceBlock } = require('./generator');
const { embedQuery, isLocal } = require('./embedder');
const { retrievalText } = require('./queryRewrite');

let retriever = null;

function getRetriever() {
  if (!retriever) {
    retriever = Retriever.load();
    if (!retriever.store) console.warn('[rag] no vector file for the configured embedding model; using BM25 only. Run `npm run rag:build`.');
    console.log(`[rag] loaded ${retriever.chunks.length} chunks from ${retriever.manifest.documents.length} documents`);
  }
  return retriever;
}

// Load the index and, for an on-device model, the model weights, before the first question.
async function warmup() {
  const r = getRetriever();
  if (r.store && isLocal(r.embedding.model)) {
    const t = Date.now();
    await embedQuery('warm up', r.embedding);
    console.log(`[rag] embedding model ${r.embedding.model} ready in ${Date.now() - t} ms`);
  }
}

// Follow-ups such as "what is the punishment for it?" carry no topic of their own, so
// retrieve with the previous question attached.
function retrievalQuery(question, history) {
  const prev = [...history].reverse().find(m => m.role === 'user');
  const words = question.trim().split(/\s+/).length;
  const anaphoric = /\b(it|this|that|these|those|same|above|iska|uska|ismein|iske)\b/i.test(question);
  return prev && (words <= 6 || (anaphoric && words <= 14)) ? `${prev.content}\n${question}` : question;
}

/**
 * @param {string} question
 * @param {{history?: {role: 'user'|'assistant', content: string}[]}} [opts]
 */
async function answer(question, { history = [], model, fallbacks } = {}) {
  const r = getRetriever();
  const query = await retrievalText(retrievalQuery(question, history));
  let result;
  try {
    result = await r.search(query);
  } catch (err) {
    // Embedding API unavailable (quota, outage): lexical retrieval still works.
    console.warn('[rag] dense retrieval failed, falling back to BM25:', err.message);
    result = await r.search(query, { mode: 'bm25' });
  }
  const t = Date.now();
  const gen = await generate(question, result.hits, { history, ...(model && { model }), ...(fallbacks && { fallbacks }) });
  const sources = result.hits.map((h, i) => {
    const c = h.chunk;
    const doc = r.docs.get(c.docId);
    return {
      n: i + 1,
      provision: c.provision,
      label: `${c.short} ${c.label}${c.part ? ` (part ${c.part})` : ''}`,
      heading: c.heading,
      act: c.act,
      status: c.status,
      page: c.page,
      url: `/library/${doc.file}#page=${c.page}`,
      excerpt: c.text.slice(0, 320),
      cited: gen.cited.includes(i + 1)
    };
  });
  // `context` is exactly what the model saw (used by the evaluation judge).
  return { answer: gen.answer, sources, model: gen.model, context: sourceBlock(result.hits), timings: { ...result.timings, generateMs: Date.now() - t } };
}

module.exports = { answer, getRetriever, retrievalQuery, warmup };
