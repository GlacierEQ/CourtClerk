const { GoogleGenAI, Type } = require('@google/genai');
const { modelConfig, FALLBACK_MODELS } = require('../rag/generator');

const MODEL = process.env.GEMINI_CHAT_MODEL || 'gemini-3-flash-preview';
// Roughly 150 pages of text; longer documents are truncated with a note.
const MAX_CHARS = 400000;

let client = null;
function getClient() {
  if (!client) {
    if (!process.env.GEMINI_API_KEY) throw new Error('Gemini API key not set.');
    client = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });
  }
  return client;
}

const SCHEMA = {
  type: Type.OBJECT,
  properties: {
    overview: { type: Type.STRING, description: 'What the document is and does, in 2-4 plain-language sentences.' },
    keyPoints: { type: Type.ARRAY, items: { type: Type.STRING }, description: '4-8 key points (parties, money, dates, obligations, rights, termination). Each starts with a short label in **bold** followed by a colon.' },
    keywords: { type: Type.ARRAY, items: { type: Type.STRING }, description: 'Up to 12 key legal terms or concepts in the document.' },
    trickyTerms: { type: Type.ARRAY, items: { type: Type.STRING }, description: 'Clauses a reader should be careful about (liability, penalties, auto-renewal, waivers, arbitration, termination), each explained in one sentence.' }
  },
  required: ['overview', 'keyPoints', 'keywords', 'trickyTerms'],
  propertyOrdering: ['overview', 'keyPoints', 'keywords', 'trickyTerms']
};

/**
 * Summarises a legal document and extracts keywords and tricky terms.
 * @param {string} text - The text to summarize.
 * @returns {Promise<{text: string, keywords: string[], trickyTerms: string[], truncated: boolean}>}
 */
async function summarizeDocumentWithGemini(text) {
  const truncated = text.length > MAX_CHARS;
  const body = truncated ? text.slice(0, MAX_CHARS) : text;
  const prompt = `Summarize the following legal document for a non-lawyer in India. Be accurate and neutral; do not invent clauses that are not in the document.\n\nDocument:\n"""\n${body}\n"""`;

  const request = model => getClient().models.generateContent({
    model,
    contents: prompt,
    config: {
      responseMimeType: 'application/json',
      responseSchema: SCHEMA,
      temperature: 0.2,
      ...modelConfig(model)
    }
  });

  // Same fallback chain as chat answers when a model is busy or out of quota.
  const chain = [MODEL, ...FALLBACK_MODELS.filter(m => m !== MODEL)];
  let res;
  for (const [i, model] of chain.entries()) {
    try {
      res = await request(model);
      break;
    } catch (err) {
      if (!/429|503|RESOURCE_EXHAUSTED|UNAVAILABLE|high demand/i.test(String(err.message)) || i === chain.length - 1) throw err;
    }
  }
  const parsed = JSON.parse(res.text);
  // The layout is assembled here rather than trusting Markdown line breaks inside JSON,
  // which models often flatten onto a single line.
  const points = (parsed.keyPoints || []).filter(Boolean).map(p => `- ${p.replace(/^[-*]\s+/, '')}`);
  const summary = [parsed.overview || '', points.length ? `**Key points**\n\n${points.join('\n')}` : ''].filter(Boolean).join('\n\n');
  return {
    text: summary,
    keywords: (parsed.keywords || []).filter(Boolean),
    trickyTerms: (parsed.trickyTerms || []).filter(Boolean),
    truncated
  };
}

module.exports = { summarizeDocumentWithGemini };
