// On-device sentence embeddings (ONNX via transformers.js). No API quota, no per-query
// network round trip, and user questions never leave the server for retrieval.
const path = require('path');

// Prompt format and pooling as documented on each model card.
const MODELS = {
  'Xenova/bge-small-en-v1.5': { dims: 384, maxTokens: 512, pooling: 'cls', query: 'Represent this sentence for searching relevant passages: ', doc: () => '' },
  'Xenova/bge-base-en-v1.5': { dims: 768, maxTokens: 512, pooling: 'cls', query: 'Represent this sentence for searching relevant passages: ', doc: () => '' },
  'Xenova/multilingual-e5-small': { dims: 384, maxTokens: 512, pooling: 'mean', query: 'query: ', doc: () => 'passage: ' },
  'onnx-community/embeddinggemma-300m-ONNX': { dims: 768, maxTokens: 512, pooling: 'model', dtype: 'q8', query: 'task: search result | query: ', doc: title => `title: ${title || 'none'} | text: ` }
};

const loaded = new Map();

async function load(name) {
  if (!MODELS[name]) throw new Error(`Unknown local embedding model "${name}". Known: ${Object.keys(MODELS).join(', ')}`);
  if (!loaded.has(name)) {
    loaded.set(name, (async () => {
      const { AutoTokenizer, AutoModel, env } = require('@huggingface/transformers');
      env.cacheDir = process.env.RAG_MODEL_CACHE || path.join(__dirname, 'models');
      const spec = MODELS[name];
      const tokenizer = await AutoTokenizer.from_pretrained(name);
      const model = await AutoModel.from_pretrained(name, { dtype: spec.dtype || 'q8' });
      return { tokenizer, model, spec };
    })());
  }
  return loaded.get(name);
}

function normalizeRows(data, rows, dims) {
  const out = [];
  for (let r = 0; r < rows; r++) {
    const v = data.slice(r * dims, (r + 1) * dims);
    let n = 0;
    for (let i = 0; i < dims; i++) n += v[i] * v[i];
    n = Math.sqrt(n) || 1;
    for (let i = 0; i < dims; i++) v[i] /= n;
    out.push(Float32Array.from(v));
  }
  return out;
}

async function encode(name, texts) {
  const { tokenizer, model, spec } = await load(name);
  const inputs = tokenizer(texts, { padding: true, truncation: true, max_length: spec.maxTokens });
  const output = await model(inputs);
  if (spec.pooling === 'model' && output.sentence_embedding) {
    const t = output.sentence_embedding;
    return normalizeRows(t.data, t.dims[0], t.dims[1]);
  }
  const hidden = output.last_hidden_state;
  const [batch, seq, dims] = hidden.dims;
  const mask = inputs.attention_mask.data;
  const pooled = new Float32Array(batch * dims);
  for (let b = 0; b < batch; b++) {
    if (spec.pooling === 'cls') {
      pooled.set(hidden.data.subarray(b * seq * dims, b * seq * dims + dims), b * dims);
      continue;
    }
    let count = 0;
    for (let s = 0; s < seq; s++) {
      if (!Number(mask[b * seq + s])) continue;
      count++;
      const off = (b * seq + s) * dims;
      for (let i = 0; i < dims; i++) pooled[b * dims + i] += hidden.data[off + i];
    }
    for (let i = 0; i < dims; i++) pooled[b * dims + i] /= count || 1;
  }
  return normalizeRows(pooled, batch, dims);
}

/**
 * @param {Array<string|{title: string, text: string}>} items
 * @param {{model: string, task: 'query'|'document', batchSize?: number}} opts
 */
async function embedLocal(items, { model, task, batchSize = 16 }) {
  const spec = MODELS[model];
  if (!spec) throw new Error(`Unknown local embedding model "${model}"`);
  const texts = items.map(x => {
    const { title, text } = typeof x === 'string' ? { title: '', text: x } : x;
    return (task === 'query' ? spec.query : spec.doc(title)) + text;
  });
  // Length-sorted batches waste far less compute on padding.
  const order = texts.map((t, i) => i).sort((a, b) => texts[a].length - texts[b].length);
  const out = new Array(texts.length);
  for (let s = 0; s < order.length; s += batchSize) {
    const idx = order.slice(s, s + batchSize);
    const vecs = await encode(model, idx.map(i => texts[i]));
    idx.forEach((i, j) => (out[i] = vecs[j]));
  }
  return out;
}

module.exports = { embedLocal, LOCAL_MODELS: MODELS, loadLocalModel: load };
