const path = require('path');

// Every value here was chosen from the evaluation in rag/eval (see rag.md).
module.exports = {
  paths: {
    docs: path.join(__dirname, '..', 'docs'),
    index: path.join(__dirname, 'index')
  },
  embedding: {
    // On-device ONNX model (see rag.md for the comparison). Gemini models also work
    // ("gemini-embedding-2"), but the free tier allows only 1,000 texts per day.
    model: process.env.RAG_EMBED_MODEL || 'local:Xenova/bge-small-en-v1.5',
    dims: Number(process.env.RAG_EMBED_DIMS) || 768, // Gemini models only; local models use their native size
    // Gemini free tier allows 100 texts and 30,000 tokens per minute per embedding model;
    // raise these on a paid key to build faster.
    textsPerMinute: Number(process.env.RAG_EMBED_RPM) || 100,
    tokensPerMinute: Number(process.env.RAG_EMBED_TPM) || 30000
  },
  generation: {
    model: process.env.GEMINI_CHAT_MODEL || 'gemini-3-flash-preview',
    temperature: 0.2,
    maxOutputTokens: 2048
  },
  retrieval: {
    topK: 8,            // provisions handed to the LLM
    candidates: 50,     // per-retriever depth before fusion
    rrfK: 60,           // reciprocal-rank-fusion constant
    // Tuned on the dev half of rag/eval/dataset.json, confirmed on the test half.
    weights: { bm25: 0.5, dense: 1 },
    headingBoost: true,
    actScope: true,
    counterparts: 'old-to-new', // false | 'old-to-new' | 'both'
    maxPartsPerProvision: 2
  }
};
