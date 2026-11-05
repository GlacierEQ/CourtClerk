// Hindi / Hinglish questions are translated to English legal terms for retrieval only
// (the statutes and the embedding model are English); the answer is still written in
// the user's language. English questions skip this step entirely.
const { GoogleGenAI } = require('@google/genai');
const { modelConfig } = require('./generator');

const MODEL = process.env.RAG_REWRITE_MODEL || 'gemini-2.5-flash-lite';
// Common romanised Hindi function words (excluding ones that are also English, like "the", "to", "me").
const HINDI_WORDS = new Set(('kya kyu kyun kaise kab kaun kaunsa kaunsi kahan hai hain tha thi hoga hogi ka ki ke ko se mein ' +
  'nahi nahin aur bhi toh wala wali mera meri mere mujhe humein aap apna apni unka uska iska kar karu karun ' +
  'karein kare karna karta karti gaya gayi diya liya raha rahi sakta sakti sakte chahiye liye agar lekin jab abhi sirf ' +
  'kuch koi bahut bina wapas milega milegi').split(' '));

let client = null;

function needsTranslation(text) {
  if (/[ऀ-ॿ]/.test(text)) return true; // Devanagari
  const words = text.toLowerCase().match(/[a-z]+/g) || [];
  const hits = words.filter(w => HINDI_WORDS.has(w)).length;
  return hits >= 2 && hits / words.length >= 0.2;
}

// Translations already made (the evaluation seeds this so every stage sees the same text).
const cache = new Map();
const seedCache = entries => Object.entries(entries).forEach(([q, t]) => cache.set(q, t));

/** @returns {Promise<string>} the retrieval query (original + English rendering when translated) */
async function retrievalText(question) {
  if (cache.has(question)) return cache.get(question);
  if (!needsTranslation(question) || !process.env.GEMINI_API_KEY) return question;
  try {
    if (!client) client = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });
    const res = await client.models.generateContent({
      model: MODEL,
      contents: `Translate this question from Hindi/Hinglish into plain English, using the Indian legal terms a lawyer would search for (e.g. "talaq" -> "divorce", "dahej" -> "dowry"). Output only the translated question.\n\n${question}`,
      config: { temperature: 0, maxOutputTokens: 120, ...modelConfig(MODEL), abortSignal: AbortSignal.timeout(12000) }
    });
    const english = (res.text || '').trim();
    if (!english) return question;
    if (cache.size > 2000) cache.clear(); // bounded memo of repeated questions
    cache.set(question, `${english}\n${question}`);
    return cache.get(question);
  } catch (err) {
    return question; // retrieval still works on the original text
  }
}

module.exports = { retrievalText, needsTranslation, seedCache };
