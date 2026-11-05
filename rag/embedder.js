// Embeddings: on-device ONNX models ("local:<hf-id>") or the Gemini API, both returning
// L2-normalised vectors. Gemini calls retry on quota and transient errors.
const { GoogleGenAI } = require('@google/genai');
const { embedLocal, LOCAL_MODELS } = require('./localEmbedder');

const isLocal = model => model.startsWith('local:');

// File-name-safe identifier for a model + dimensionality, e.g. "local_Xenova_bge-small-en-v1.5-384".
function modelTag(model, dims) {
  const d = isLocal(model) ? LOCAL_MODELS[model.slice('local:'.length)].dims : dims;
  return `${model.replace(/[^a-zA-Z0-9.-]+/g, '_')}-${d}`;
}

let client = null;
function getClient() {
  if (!client) {
    if (!process.env.GEMINI_API_KEY) throw new Error('GEMINI_API_KEY is not configured');
    client = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });
  }
  return client;
}

const sleep = ms => new Promise(r => setTimeout(r, ms));

function normalize(values) {
  let norm = 0;
  for (const v of values) norm += v * v;
  norm = Math.sqrt(norm) || 1;
  return Float32Array.from(values, v => v / norm);
}

// gemini-embedding-001 takes a taskType field; gemini-embedding-2 ignores that field and is
// steered with documented text prefixes instead ("task: search result | query: ...",
// "title: ... | text: ...").
function prepare(model, items, task) {
  const asItem = x => (typeof x === 'string' ? { title: '', text: x } : x);
  if (model.startsWith('gemini-embedding-2')) {
    const contents = items.map(asItem).map(({ title, text }) =>
      task === 'query' ? `task: search result | query: ${text}` : `title: ${title || 'none'} | text: ${text}`
    );
    return { contents, config: {} };
  }
  return {
    contents: items.map(x => asItem(x).text),
    config: { taskType: task === 'query' ? 'RETRIEVAL_QUERY' : 'RETRIEVAL_DOCUMENT' }
  };
}

/**
 * @param {Array<string|{title: string, text: string}>} items
 * @param {{model: string, dims: number, task: 'query'|'document'}} opts
 * @returns {Promise<Float32Array[]>} unit-length vectors
 */
async function embed(items, { model, dims, task }) {
  if (isLocal(model)) return embedLocal(items, { model: model.slice('local:'.length), task });
  const { contents, config } = prepare(model, items, task);
  for (let attempt = 1; ; attempt++) {
    try {
      const res = await getClient().models.embedContent({
        model,
        contents,
        config: { ...config, outputDimensionality: dims, abortSignal: AbortSignal.timeout(90000) }
      });
      return res.embeddings.map(e => normalize(e.values));
    } catch (err) {
      const msg = String(err && err.message);
      // A daily quota will not recover by waiting a minute.
      if (/PerDay/i.test(msg)) throw err;
      const retryable = /429|RESOURCE_EXHAUSTED|500|503|UNAVAILABLE|INTERNAL|fetch failed|ECONNRESET|deadline|abort|timeout/i.test(msg);
      if (!retryable || attempt >= 8) throw err;
      const hinted = msg.match(/retry in ([\d.]+)s/i) || msg.match(/"retryDelay":\s*"(\d+)s"/);
      const wait = hinted ? Math.ceil(parseFloat(hinted[1]) * 1000) + 500 : Math.min(60000, 2000 * 2 ** (attempt - 1));
      await sleep(wait);
    }
  }
}

async function embedQuery(text, { model, dims }) {
  const [vec] = await embed([text], { model, dims, task: 'query' });
  return vec;
}

// Slightly conservative token estimate (measured: 4.49 characters per token on this corpus).
const estimateTokens = text => Math.ceil(text.length / 4.2) + 8;

module.exports = { embed, embedQuery, estimateTokens, isLocal, modelTag };
