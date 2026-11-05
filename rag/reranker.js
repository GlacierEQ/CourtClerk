// Optional listwise LLM reranker (evaluated in rag/eval; off in production, see rag.md).
const { GoogleGenAI } = require('@google/genai');
const { modelConfig } = require('./generator');

const MODEL = process.env.RAG_RERANK_MODEL || 'gemini-2.5-flash-lite';
let client = null;

async function llmRerank(query, hits) {
  if (!client) client = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });
  const list = hits
    .map((h, i) => `[${i}] ${h.chunk.short} ${h.chunk.label} — ${h.chunk.heading}\n${h.chunk.text.slice(0, 350).replace(/\s+/g, ' ')}`)
    .join('\n\n');
  const prompt = `Question: ${query}\n\nCandidate provisions of Indian law:\n\n${list}\n\nReturn a JSON array with the numbers of the candidates that help answer the question, most useful first. Include at most 10.`;
  const res = await client.models.generateContent({
    model: MODEL,
    contents: prompt,
    config: { responseMimeType: 'application/json', temperature: 0, ...modelConfig(MODEL) }
  });
  let order = [];
  try {
    order = JSON.parse(res.text.replace(/^\s*```(?:json)?\s*|\s*```\s*$/g, '')).map(Number).filter(i => Number.isInteger(i) && i >= 0 && i < hits.length);
  } catch (err) {
    return hits;
  }
  const seen = new Set(order);
  return [...[...new Set(order)].map(i => hits[i]), ...hits.filter((h, i) => !seen.has(i))];
}

module.exports = { llmRerank, MODEL };
