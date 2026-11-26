This project is deployed on render:
**Live Preview**: https://courtclerk.onrender.com/

---

# 🏛️ CourtClerk

**CourtClerk** is an AI legal assistant for Indian central law. It answers questions from the **official text of 40 statutes**, from the Constitution of India to the Bharatiya Nyaya Sanhita, and cites the exact section it relied on, with a link to that page of the Government PDF.

Under the hood it is a retrieval-augmented generation (RAG) pipeline: the question is matched against every section, article and rule of the indexed Acts, and Gemini writes the answer **only from the retrieved provisions**. Design decisions and evaluation are documented in [rag.md](rag.md); the latest metrics are in [results.txt](results.txt).

---

## 📜 SCOPE

40 official documents in [`docs/`](docs/) (see [`docs/manifest.json`](docs/manifest.json) for sources):

| Area | Documents |
|---|---|
| **Constitutional** | Constitution of India (as on 10 September 2026) |
| **Criminal** | BNS 2023, BNSS 2023, BSA 2023, and the repealed IPC, CrPC and Evidence Act (still applied to pre-1 July 2024 cases), POCSO, SC/ST (Prevention of Atrocities) Act |
| **Civil & procedure** | CPC, Contract Act, Specific Relief, Limitation, Transfer of Property, Arbitration, Negotiable Instruments, RTI, Legal Services Authorities, Motor Vehicles |
| **Family & succession** | Hindu Marriage, Special Marriage, Hindu Succession, Hindu Adoptions and Maintenance, Domestic Violence, Dowry Prohibition, Muslim Women (Protection of Rights on Marriage), Dissolution of Muslim Marriages, Guardians and Wards, Prohibition of Child Marriage, Senior Citizens, Indian Succession |
| **Labour** | Code on Wages, Industrial Relations Code, Code on Social Security, OSH Code, POSH Act |
| **Consumer & property** | Consumer Protection Act 2019, RERA |
| **Technology & data** | IT Act 2000, Digital Personal Data Protection Act 2023 |

CourtClerk covers **central** laws only, not state amendments or case law.

---

## 🚀 FEATURES

1. **Grounded legal Q&A**: answers cite provisions inline (`[1]`, `[2]`); each citation opens the official PDF at the right page. Works in English, Hindi and Hinglish.
2. **Old law ↔ new law**: questions about the IPC, CrPC or Evidence Act automatically bring in the BNS, BNSS or BSA counterpart (an automatically derived cross-reference of ~1,100 provisions).
3. **Legal community**: clients post matters, advocates apply, and the two chat privately in real time.
4. **Document summarizer**: upload a PDF, DOCX or TXT contract or notice and get a plain-language summary with risky clauses flagged.
5. **Rate limiting** on every route, with tighter limits on login, sign-up and the AI endpoints.

---

## 🧠 HOW IT WORKS

```
question ──► Hinglish? translate for retrieval ──► citation detector ("Section 302 IPC", "Art. 21")
                                                         │
          BM25 (lexical)  ┐                              ▼
                          ├─► weighted RRF fusion ─► cited provisions pinned first
 bge-small-en (semantic)  ┘                              │
                                                         ▼
                       repealed-code hits pull in their BNS/BNSS/BSA counterparts
                                                         │
                                                         ▼
                    Gemini (gemini-3-flash-preview) answers ONLY from the 8 provisions, citing [n]
```

Details, alternatives considered and measurements: **[rag.md](rag.md)**.

---

## 🛠️ TECH STACK

- **Node.js / Express**, **MongoDB** (Mongoose), **EJS**, **Socket.io**, Passport
- **Gemini API** (`@google/genai`): answer generation, summaries, Hinglish query translation
- **On-device embeddings**: `bge-small-en-v1.5` (ONNX via `@huggingface/transformers`)
- **Retrieval**: BM25 + int8 vector search in plain JavaScript (no vector database needed)
- `marked` + `sanitize-html` for server-side Markdown rendering, `express-rate-limit`

---

## 📥 INSTALLATION & SETUP

Requires **Node.js 22.12+** and a MongoDB database. No Python is needed.

```bash
git clone https://github.com/Hero0p/CourtClerk.git
cd CourtClerk
npm install
cp .env.example .env   # then fill in MONGODB_URI, SESSION_SECRET, GEMINI_API_KEY
npm start              # http://localhost:3000
```

The index (`rag/index/`) is committed, so the app works right after `npm install`. On first start the embedding model (~35 MB) is downloaded from Hugging Face into `rag/models/`.

### RAG commands

| Command | What it does |
|---|---|
| `npm run docs:fetch` | Re-download the official PDFs listed in `docs/manifest.json` |
| `npm run rag:build` | Parse the PDFs, chunk by provision, build the cross-reference and embeddings |
| `npm run rag:labels` | Show the provision behind every evaluation label |
| `npm run rag:eval` | Retrieval, ablation and chunking evaluation (no API cost), then rewrite `results.txt` |
| `npm run rag:eval:generation` | End-to-end answer evaluation, RAG vs the old prompt-only app (~190 Gemma API calls) |

### Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | (required) | Gemini API key |
| `MONGODB_URI` | `mongodb://localhost:27017/legal-ai-chat` | Database |
| `SESSION_SECRET` | (required in production) | Session signing |
| `GEMINI_CHAT_MODEL` | `gemini-3-flash-preview` | Answer model (falls back to `gemini-2.5-flash` when busy) |
| `RAG_EMBED_MODEL` | `local:Xenova/bge-small-en-v1.5` | Embedding model; `gemini-embedding-2` works with a paid key after `npm run rag:build` |

---

## 📄 LICENSE

This project is open-source under the [MIT License](LICENSE). Statute texts are © Government of India, sourced from India Code and the Legislative Department.

---

## 👥 CREDITS

Developed by a passionate team of legal-tech enthusiasts aiming to bridge the gap between law and accessibility through AI.

backend : Nishant Chaudhary
frontend : Sameer Kaushik.
community section : Pradhuman Singh Rajvi
research and debugging : Pranshul Gupta.
