// Grounded answer generation: the model sees only the retrieved provisions, must cite
// them as [n], and must say so when they do not answer the question.
const { GoogleGenAI } = require('@google/genai');
const config = require('./config');

// Tried in order when the primary model is overloaded or out of quota (the free tier
// allows only ~20 requests a day per Gemini model; Gemma models have separate quotas).
const FALLBACK_MODELS = ['gemini-2.5-flash', 'gemma-4-26b-a4b-it'];

// Thinking controls differ by family and Gemma has none.
function modelConfig(model) {
  if (model.startsWith('gemini-3')) return { thinkingConfig: { thinkingLevel: 'low' } };
  if (model.startsWith('gemini-2.5')) return { thinkingConfig: { thinkingBudget: 0 } };
  return {};
}

let client = null;
function getClient() {
  if (!client) {
    if (!process.env.GEMINI_API_KEY) throw new Error('GEMINI_API_KEY is not configured');
    client = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });
  }
  return client;
}

const SYSTEM_PROMPT = `You are CourtClerk, a legal information assistant for Indian central law.

You are given numbered SOURCES: verbatim provisions from official Indian statutes (Government of India texts from India Code and the Legislative Department). Answer the user's question using ONLY these sources.

Rules:
1. Ground every legal statement in the sources and cite it inline with its number, e.g. "punishable with imprisonment for life [2]"; for two sources write [2][3]. Never mention a section, article, case or penalty that is not in the sources, even one you are sure of. Do not cite case law at all.
2. Name provisions the way Indian lawyers do: "Section 103 of the Bharatiya Nyaya Sanhita, 2023 (BNS)", "Article 21 of the Constitution".
3. Criminal law changed on 1 July 2024: the BNS, BNSS and BSA replaced the IPC, CrPC and Evidence Act. If both an old and a new provision are in the sources, say the new law applies to offences committed (or proceedings begun) on or after 1 July 2024 and the old one before that. Prefer the new law for present-day situations.
4. If the sources answer only part of the question, answer that part and say which part the indexed statutes do not cover. If they contain nothing relevant, say so plainly. Never fill a gap from memory.
5. Questions in Hindi or Hinglish about Indian law are in scope. Only if the question is not about Indian law at all, briefly say you can only help with Indian legal questions.
6. Reply in the user's language and register (English, Hindi or Hinglish).
7. Format in Markdown: start with a direct 1-2 sentence answer, then short sections such as "**What the law says**" and "**What you can do**" (practical, lawful next steps) when useful. Use bullet points, keep it under about 350 words unless the user asks for detail.
8. End with one italic line: *This is general legal information, not legal advice. Consult an advocate for your specific situation.*`;

function sourceBlock(hits) {
  return hits
    .map((h, i) => {
      const c = h.chunk;
      const status = c.status === 'repealed' ? 'REPEALED w.e.f. 1 July 2024; applies to earlier cases' : 'in force';
      const part = c.part ? ` (part ${c.part})` : '';
      return `[${i + 1}] ${c.short} ${c.label}${c.heading ? ' — ' + c.heading : ''}${part}\nAct: ${c.act} (${status})${c.chapter ? '\nChapter: ' + c.chapter : ''}\n${c.text}`;
    })
    .join('\n\n---\n\n');
}

function buildContents(question, hits, history = []) {
  const turns = history.slice(-6).map(m => ({ role: m.role === 'assistant' ? 'model' : 'user', parts: [{ text: m.content.slice(0, 1500) }] }));
  const user = `SOURCES:\n\n${hits.length ? sourceBlock(hits) : '(no sources were retrieved)'}\n\n===\n\nQUESTION: ${question}`;
  return [...turns, { role: 'user', parts: [{ text: user }] }];
}

async function callModel(model, contents) {
  const res = await getClient().models.generateContent({
    model,
    contents,
    config: {
      systemInstruction: SYSTEM_PROMPT,
      temperature: config.generation.temperature,
      maxOutputTokens: config.generation.maxOutputTokens,
      ...modelConfig(model)
    }
  });
  return res.text || '';
}

/**
 * @returns {Promise<{answer: string, model: string, cited: number[]}>}
 */
async function generate(question, hits, { history = [], model = config.generation.model, fallbacks = FALLBACK_MODELS } = {}) {
  const contents = buildContents(question, hits, history);
  const chain = [model, ...fallbacks.filter(m => m !== model)];
  let answer;
  let used;
  for (const [i, candidate] of chain.entries()) {
    try {
      answer = await callModel(candidate, contents);
      // An empty reply (seen occasionally from Gemma) is a failure, not an answer.
      if (!answer.trim()) throw new Error(`empty response from ${candidate}`);
      used = candidate;
      break;
    } catch (err) {
      const retryable = /429|503|RESOURCE_EXHAUSTED|UNAVAILABLE|overloaded|high demand|empty response/i.test(String(err.message));
      if (!retryable || i === chain.length - 1) throw err;
    }
  }
  const cited = [...new Set([...answer.matchAll(/\[(\d{1,2}(?:\s*,\s*\d{1,2})*)\]/g)].flatMap(m => m[1].split(',').map(Number)))].filter(n => n >= 1 && n <= hits.length);
  return { answer: answer.trim(), model: used, cited };
}

module.exports = { generate, buildContents, sourceBlock, modelConfig, SYSTEM_PROMPT, FALLBACK_MODELS };
