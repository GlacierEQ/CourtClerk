// Legacy, non-RAG answer path (the original CourtClerk behaviour: the model answers
// from its own memory). The app now uses rag/; this is kept as the baseline that
// rag/eval/evaluate.js compares the RAG pipeline against.
const { GoogleGenAI } = require("@google/genai");
const { modelConfig } = require("../rag/generator");

// Get API key from environment variable
const apiKey = process.env.GEMINI_API_KEY;

if (!apiKey) {
    console.warn("GEMINI_API_KEY not found in environment variables");
}

let ai = null;

async function getLegalAdvice(query, { model = "gemini-3-flash-preview" } = {}) {
    try {
        if (!apiKey) {
            throw new Error("GEMINI_API_KEY is not configured");
        }
        ai = ai || new GoogleGenAI({ apiKey });

        const prompt =
            "You are an AI Legal Assistant specialized in Indian laws. " +
            "Provide legal advice strictly based on the following sources: " +
            "the Indian Constitution, the Indian Penal Code (IPC), the Code of Criminal Procedure (CrPC), " +
            "Supreme Court and High Court judgments, and authoritative legal commentaries.\n\n" +
            "User Query: " + query + "\n\n" +
            "Provide a detailed and legally accurate response with references to relevant sections, laws, or case laws.";

        const response = await ai.models.generateContent({
            model,
            contents: [{ role: "user", parts: [{ text: prompt }] }],
            config: modelConfig(model)
        });

        return response.text;
    } catch (error) {
        console.error("Error in geminiService:", error);
        // Return a user-friendly error message or rethrow
        throw new Error("Failed to get response from Legal AI");
    }
}

module.exports = {
    getLegalAdvice
};
