# CourtClerk RAG: design, choices and evaluation

CourtClerk used to send the user's question straight to Gemini with a prompt that said "answer from the Constitution, IPC and CrPC". The model answered from memory: it could not show where an answer came from, it could invent section numbers, and it kept citing the IPC and CrPC more than two years after the Bharatiya Nyaya Sanhita (BNS) and Bharatiya Nagarik Suraksha Sanhita (BNSS) replaced them.

This document describes the retrieval-augmented generation (RAG) pipeline that replaces it: which documents it reads, how they are cut up, how questions are matched to provisions, how answers are generated, and, for every one of those decisions, what was measured and which alternatives lost. The raw numbers are in [results.txt](results.txt); everything here can be reproduced with the commands at the end.

## Contents

1. [Summary](#1-summary)
2. [Corpus](#2-corpus)
3. [From PDF to provisions](#3-from-pdf-to-provisions)
4. [Chunking](#4-chunking)
5. [Embedding model](#5-embedding-model)
6. [Vector store](#6-vector-store)
7. [Retrieval algorithm](#7-retrieval-algorithm)
8. [Old law ↔ new law cross-reference](#8-old-law--new-law-cross-reference)
9. [Answer generation](#9-answer-generation)
10. [Evaluation](#10-evaluation)
11. [Limitations and next steps](#11-limitations-and-next-steps)
12. [Reproducing everything](#12-reproducing-everything)

---

## 1. Summary

| Component | Choice | Main reason |
|---|---|---|
| Corpus | 40 official central statutes (Constitution + 39 Acts), 2,822 pages | Government texts from India Code and the Legislative Department; repealed IPC/CrPC/Evidence Act kept for pre-2024 cases |
| Parsing | Font-size- and position-aware PDF extraction, provision-level structure parser | Recovers 5,439 of 5,440 provisions listed in the Acts' own tables of contents (the one miss, Art. 238, has no text) |
| Chunking | One chunk per section / article / rule, long ones split at sub-sections, each with a header | Beats fixed 1,000-character windows on every metric (§4) |
| Embeddings | `bge-small-en-v1.5`, on-device (ONNX, int8 index) | Best measured quality of 4 local models; 9 ms per query; 3.2 MB index; no API quota. Gemini embeddings were ruled out by the free-tier limit of 1,000 texts/day (§5) |
| Vector store | Exact cosine search over an int8 matrix, in process | 8,299 vectors: 17 ms; quantisation costs nothing measurable; no extra infrastructure (§6) |
| Retrieval | BM25 + dense, weighted Reciprocal Rank Fusion, citation routing, act scoping, heading boost, old→new counterparts, Hinglish query translation | nDCG@10 0.474 (BM25) → 0.601 (dense) → **0.728** (full pipeline); Recall@8 **0.814**, Hit@8 0.901 |
| Reranking | None | Even a perfect reranker of the top 20 could add at most +0.033 Hit@8; a real one costs an LLM call per question (§7) |
| Generation | `gemini-3-flash-preview` (fallbacks `gemini-2.5-flash`, `gemma-4-26b-a4b-it`), low thinking, temperature 0.2, strict citation prompt | Same judged correctness as the old prompt-only app (4.66/5), but 94% of answers fully supported by their cited sources, current code cited 75% vs 56%, off-topic requests declined 100% vs 80%, answers 2.5× shorter (§10.4) |

---

## 2. Corpus

### What is indexed

All 40 documents are the official English texts, downloaded by `npm run docs:fetch` from the URLs recorded in [`docs/manifest.json`](docs/manifest.json):

| Area | Documents | Pages | Provisions | Chunks |
|---|---|---:|---:|---:|
| Constitutional | Constitution of India, as on 10 September 2026 (includes the 106th Amendment: women's reservation) | 402 | 503 articles | 710 |
| Criminal | BNS 2023, BNSS 2023, BSA 2023, IPC 1860, CrPC 1973, Evidence Act 1872, POCSO 2012, SC/ST (Prevention of Atrocities) 1989 | 905 | 2,425 | 2,979 |
| Civil & procedure | CPC 1908, Contract 1872, Specific Relief 1963, Limitation 1963, Transfer of Property 1882, Arbitration 1996, Negotiable Instruments 1881, RTI 2005, Legal Services Authorities 1987, Motor Vehicles 1988 | 800 | 1,246 sections + 694 CPC rules | 2,509 |
| Family & succession | Hindu Marriage, Special Marriage, Hindu Succession, Hindu Adoptions & Maintenance, Domestic Violence, Dowry Prohibition, Muslim Women (Protection of Rights on Marriage), Dissolution of Muslim Marriages, Guardians & Wards, Prohibition of Child Marriage, Senior Citizens, Indian Succession | 250 | 721 | 811 |
| Labour | Code on Wages 2019, Industrial Relations Code 2020, Code on Social Security 2020, OSH Code 2020, POSH Act 2013 | 313 | 510 | 827 |
| Consumer & property | Consumer Protection Act 2019, RERA 2016 | 83 | 199 | 258 |
| Technology & data | IT Act 2000, Digital Personal Data Protection Act 2023 | 69 | 169 | 205 |

### Why these documents

- **The README's scope** (constitutional, criminal, civil, family, labour and consumer law) decided the areas; within each, the Acts were chosen for how often ordinary people need them: FIRs, bail, arrest, cheque bounce, divorce, maintenance, inheritance, wages, consumer complaints, RTI, cyber fraud.
- **Both criminal codes.** The BNS, BNSS and BSA replaced the IPC, CrPC and Evidence Act on 1 July 2024, but offences committed before that date are still tried under the old codes, and most people (and lawyers) still think in IPC numbers. Indexing both, and linking them (§8), lets CourtClerk answer "what is 498A now?" correctly.
- **The labour codes, not the old labour Acts.** The four labour codes came into force on 21 November 2025; India Code lists the Industrial Disputes Act and Payment of Gratuity Act as repealed, so they were left out.
- **Official sources only.** Acts come from India Code (the Legislative Department's database, now at indiacode.gov.in); the Constitution is the Legislative Department's 2026 edition. For the CrPC, the file attached to India Code's central record is an OCR scan of the 1974 Gazette (with recognition errors such as `re-exl;l.mi:ne` and no later amendments), so the amended India Code text published with the same Act was used instead. Commentaries, blogs and judgments were deliberately excluded: they are not authoritative and would let the model cite non-law as law.

---

## 3. From PDF to provisions

Legal answers are only as good as the provision text, so most of the engineering went here. Code: [`rag/ingest/`](rag/ingest/).

### Text extraction ([`pdfText.js`](rag/ingest/pdfText.js))

India Code PDFs interleave the statute with amendment footnotes ("3. Subs. by Act 21 of 2000, s. 91 …"), superscript footnote markers, a large "IndiaCode" watermark, running headers and page numbers. Left in, footnotes look like section headings and pollute retrieval. Regex-only cleaning failed, so extraction works on the PDF's layout instead:

1. **Reading order.** pdf.js returns text in content-stream order, which on some pages puts the footnotes before the body. Items are sorted by their coordinates first.
2. **Font size.** Body text is the page's dominant font size; footnotes and markers are smaller. But illustrations in the IPC, Contract Act and NI Act are set in the *same* smaller size as other Acts' footnotes, so size alone deletes real law.
3. **Size + position + notation.** A footnote is the run of small lines at the *bottom* of the page that starts with a footnote number or an amendment keyword. A second pass catches pages where the body itself is scaled down to footnote size, by matching the amendment notation (`Subs./Ins./Omitted … by Act N of YYYY`, `w.e.f.`, `A.O.`) only in the lower half of the page.
4. Small details that mattered: private-use symbol-font glyphs (which hid Article 370's heading), markers glued to brackets (`9[4. Extension of Code…`), letter-spaced headings, and multi-dash variants (`—`, `―`, `––`).

### Structure parsing ([`parseAct.js`](rag/ingest/parseAct.js))

Every provision heading in these Acts follows one convention, `302. Punishment for murder.—Whoever…`, which the parser uses to split the text. It also tracks Parts and Chapters (and keeps their titles as context), sub-headings ("Right to Equality"), Schedules, the CPC's Orders and Rules (`Order XXXIX, Rule 1`), the Constitution's Preamble, and the long title of each Act. Two safeguards make it robust:

- **Table-of-contents guidance.** Each Act starts with an "Arrangement of Sections". The parser reads it and uses it to (a) recognise headings that the official text typeset without the usual dash (Evidence Act s.86, NI Act s.66), and (b) override false positives: a heading whose title matches the TOC is always accepted, and an unconfirmed one may not jump more than 25 sections ahead. Without (b), a stray footnote "10. Cf. the General Clauses Act…" swallowed Evidence Act ss.4–9.
- **Coverage is measured, not assumed.** The TOC also gives an independent check: **5,439 of the 5,440** provisions listed in the 40 tables of contents are recovered (99.98%). The one miss is Constitution Art. 238, which is "[Omitted]" and has no text. (The CPC's TOC additionally lists rule numbers such as 3A and 10B that the parser files as Order/Rule units, which is why `results.txt` reports a raw 5,603/5,648 that counts them as misses.)

Parsing is deterministic: rebuilding produces a byte-identical `chunks.json`.

---

## 4. Chunking

**Choice: one chunk per provision.** A section, article or CPC rule is the unit lawyers cite and the unit a question is about. Provisions longer than 1,800 characters (definition sections, Article 366, schedules; 703 of 6,632 provisions) are split at sub-section boundaries with a 200-character overlap, and every piece repeats the provision header. Each chunk is indexed with a context header:

```
BNS Section 103 — Punishment for murder
The Bharatiya Nyaya Sanhita, 2023 · CHAPTER VI — Of Offences Affecting the Human Body

(1) Whoever commits murder shall be punished with death or imprisonment for life, and shall also be liable to fine.
(2) When a group of five or more persons acting in concert commits murder on the ground of race, caste or community, …
```

The header matters: section text rarely names its own subject ("Whoever commits murder…"), while the heading and chapter do, and the act name lets "RTI Act" or "IPC" in a question match the right statute. Median chunk length is 746 characters (~170 tokens), 90th percentile 1,803; 8,299 chunks in total.

**Measured against the usual default**, fixed 1,000-character windows with 200 characters of overlap and no headers (9,054 windows), using the same model (bge-small) and the same untuned fusion. A window counts as relevant when it contains at least 200 characters of a labelled provision (or the whole provision, if shorter):

| Chunks | Retriever | Hit@1 | Hit@8 | Recall@8 | MRR@10 | nDCG@10 |
|---|---|---:|---:|---:|---:|---:|
| Fixed 1,000-char windows | BM25 | 0.199 | 0.543 | 0.480 | 0.322 | 0.403 |
| Fixed 1,000-char windows | Dense | 0.338 | 0.656 | 0.546 | 0.435 | 0.468 |
| Fixed 1,000-char windows | Hybrid RRF | 0.331 | 0.642 | 0.561 | 0.442 | 0.505 |
| **Provision chunks** | BM25 | 0.351 | 0.675 | 0.590 | 0.472 | 0.474 |
| **Provision chunks** | Dense | **0.490** | 0.788 | 0.703 | **0.602** | 0.601 |
| **Provision chunks** | Hybrid RRF | 0.483 | **0.821** | **0.723** | 0.594 | **0.603** |

Provision chunks win on every metric, by about 0.10–0.15 nDCG@10. Windows cut sections in half (so neither half matches well), mix the end of one section with the start of the next, and lose the heading that says what the section is about. They also make citation impossible: a window has no single section number to show the user.

---

## 5. Embedding model

### Candidates and the constraint that decided the shortlist

The first plan was Gemini's own embeddings (`gemini-embedding-001`, `gemini-embedding-2`): strong, multilingual, and the project already uses Gemini. Indexing hit the free-tier quotas of the configured key, which were measured directly from the API's errors:

| Limit (per embedding model) | Free tier |
|---|---|
| Texts per minute | 100 (each text in a batch counts as one request) |
| Tokens per minute | 30,000 |
| **Texts per day** | **1,000** |

At 1,000 texts a day, embedding the 8,299 chunks takes **nine days per model**, and in production every question also needs a query embedding, capping the whole site at 1,000 questions a day across all users. Gemini embeddings therefore could not be benchmarked on this corpus or used in production with this key. The code still supports them (`RAG_EMBED_MODEL=gemini-embedding-2`, with batching that respects both per-minute quotas and the documented `task:`/`title:` prompt format), so a paid key can switch over and re-run the evaluation.

On-device embedding models remove the quota, the network round trip and the per-query cost, and keep users' questions on the server. Four were tried (three benchmarked to completion), all run through ONNX Runtime with int8 weights:

| Model | Params | Dims | Languages | Why it was a candidate |
|---|---:|---:|---|---|
| `bge-small-en-v1.5` | 33 M | 384 | English | Strong small English retriever; tiny and fast |
| `bge-base-en-v1.5` | 110 M | 768 | English | Same family, larger: does size help here? |
| `multilingual-e5-small` | 118 M | 384 | ~100 | Could it handle Hindi/Hinglish questions? |
| `EmbeddingGemma-300M` | 308 M | 768 | 100+ | Strongest open model under 500 M parameters; the quality ceiling for local models |

### Results

Same 151 questions, same chunks, same fusion (full numbers in `results.txt`; nDCG@10 unless stated):

| Model | Dense only | Hybrid + citations | Full pipeline | Full pipeline Recall@8 | Hinglish (full) | Query embedding | Index (int8) | Process RAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **bge-small-en-v1.5** | 0.601 | **0.691** | **0.728** | **0.814** | **0.417** | **7 ms** | **3.2 MB** | **+107 MB** |
| bge-base-en-v1.5 | **0.618** | 0.681 | 0.719 | 0.808 | 0.315 | 12 ms | 6.4 MB | +180 MB |
| multilingual-e5-small | 0.563 | 0.649 | 0.682 | 0.771 | 0.207 | 8 ms | 3.2 MB | +428 MB |
| EmbeddingGemma-300M | not completed | | | | | 206 ms | 6.4 MB | ~1.9 GB |

Query embedding: one question on an idle Ryzen 5 5600H laptop CPU. RAM: memory added by loading the model into a Node process, measured one model per process (e5's large multilingual vocabulary dominates its footprint).

**Decision: `bge-small-en-v1.5`.** It gives the best full-pipeline quality of the models that fit a small server: the larger `bge-base` is slightly better as a pure vector retriever (nDCG@10 0.618 vs 0.601) but loses once fused with BM25 (0.719 vs 0.728), while costing twice the memory and three times the query time. The multilingual e5 model is worse at English and, surprisingly, also at Hinglish once questions are translated (§7), so multilinguality bought nothing. EmbeddingGemma was dropped before its benchmark finished: embedding the corpus ran at about one chunk per second on the laptop CPU (an estimated 3 hours), and with roughly 1.9 GB of resident memory and ~200 ms per query it cannot run on a 512 MB web instance anyway. It remains supported (`RAG_EMBED_MODEL=local:onnx-community/embeddinggemma-300m-ONNX`) for anyone with a bigger server who wants to measure it.

---

## 6. Vector store

**Choice: exact (brute-force) cosine search over an in-memory int8 matrix**, ~60 lines of JavaScript in [`rag/vectorStore.js`](rag/vectorStore.js).

- **Exact beats approximate at this size.** 8,299 × 384 is ~3.2 M multiply-adds per query, a few milliseconds in plain JS. Approximate indexes (HNSW, IVF) exist to avoid scanning millions of vectors; here they would add a native dependency or build step and give up some recall for no measurable speed gain.
- **int8 quantisation is free.** Each vector is stored as 384 signed bytes plus one scale. Measured on the evaluation set, int8 and float32 rankings are indistinguishable (bge-small dense nDCG@10 0.601 vs 0.602, Recall@8 0.703 vs 0.703) while the file shrinks from 12.7 MB to 3.2 MB, small enough to commit to the repository so a deploy needs no build step.
- **No database to run.** The index is three files loaded at boot. MongoDB Atlas Vector Search, pgvector, Pinecone, Qdrant or Chroma would each add a service, credentials and a network hop per query, which pays off at millions of vectors or with frequent writes; a statute corpus changes a few times a year and is rebuilt offline.

---

## 7. Retrieval algorithm

Implemented in [`rag/retriever.js`](rag/retriever.js); every component was added because it measurably fixed a failure seen in evaluation.

```
question
  │  Hindi/Hinglish? ── translate to English legal terms (Gemini Flash-Lite), retrieval only
  │  short follow-up? ── prepend the previous question
  ▼
  ├── BM25 over chunk text, heading counted twice ─────────────┐
  ├── dense: bge-small query embedding, exact cosine ─────────┤ weighted RRF
  ├── (question names an Act?) BM25 + dense within that Act ──┘ (bm25 0.5, dense 1, k = 60)
  ▼
  explicit citations ("Section 302 IPC", "u/s 498A", "Art. 21", "Order 39 Rule 1 CPC") pinned first,
  together with their BNS/BNSS/BSA (or IPC/CrPC/IEA) counterparts
  ▼
  ≤ 2 parts per provision; repealed-code hits pull in their current-law counterpart
  ▼
  top 8 chunks → generator
```

### Why hybrid, and why weighted

Legal questions come in two shapes. "What is Section 138 NI Act?" needs exact matching of identifiers, which BM25 does and embeddings do poorly; "my cheque bounced, can I sue?" needs meaning, which embeddings do and BM25 does poorly. Measured by question type (nDCG@10):

| | layman (111) | citation (20) | old→new (10) | Hinglish (10) |
|---|---:|---:|---:|---:|
| BM25 | 0.498 | 0.623 | 0.340 | 0.039 |
| Dense (bge-small) | **0.697** | 0.496 | 0.220 | 0.125 |
| Hybrid RRF, equal weights | 0.667 | 0.614 | 0.384 | 0.088 |

Plain fusion helped citations but cost the plain-English questions that dominate real use, so BM25 is down-weighted (0.5). **Reciprocal Rank Fusion** was preferred over adding normalised scores because BM25 and cosine scores live on unrelated scales; RRF needs only ranks and has one well-studied constant (k = 60).

### Components and their measured effect

Tuned on a fixed *dev* half of the questions and confirmed on the held-out *test* half (nDCG@10 / Recall@8):

| Configuration | dev | test |
|---|---|---|
| Hybrid RRF + citation routing (baseline) | 0.703 / 0.801 | 0.678 / 0.733 |
| + heading boost in BM25 | 0.708 / 0.800 | 0.683 / 0.743 |
| + act scoping | 0.703 / 0.801 | 0.683 / 0.733 |
| BM25 weight 0.5 | 0.721 / 0.821 | 0.696 / 0.775 |
| BM25 weight 1, dense 0.5 | 0.690 / 0.798 | 0.657 / 0.733 |
| **heading boost + act scope + BM25 0.5** | **0.725 / 0.824** | **0.702 / 0.782** |
| … + old→new counterparts (shipped) | 0.723 / 0.801 | 0.704 / 0.782 |

- **Citation routing.** A detector ([`rag/citations.js`](rag/citations.js)) recognises section, article and order/rule references in the forms people actually type ("u/s 302 IPC", "IPC 420", "138 NI Act", "dhara 302", "O. 7 R. 11 CPC") and pins those provisions to the top. It takes citation questions from nDCG@10 0.614 to **1.000** and old→new questions from 0.384 to **0.938**: no ranking model reliably puts "Section 498A" first among 8,299 chunks that all say "Section".
- **Heading boost.** Counting a provision's heading twice in BM25 lets "punishment for murder" find the section titled exactly that.
- **Act scoping.** When a question names an Act without a section ("under the RTI Act"), an extra BM25 and dense ranking restricted to that Act joins the fusion. It rarely triggers in the evaluation set but never hurt.
- **Old→new counterparts.** Retrieval metrics barely move (labels already list both codes), but without it a question like "punishment for murder now that the IPC is gone?" retrieved only IPC sections, and the model correctly refused to state the BNS punishment it had not been shown. The generation evaluation measures the effect (§10.4).
- **Hinglish query translation** ([`rag/queryRewrite.js`](rag/queryRewrite.js)). No embedding model handled romanised Hindi (best nDCG@10: 0.147). A word-list detector flags Hindi/Hinglish questions (all 10 Hinglish questions caught, none of the other 146 dataset questions flagged) and a Gemini Flash-Lite call rewrites only those into English legal terms for retrieval. Hinglish nDCG@10 rises from 0.088 to **0.417**; English questions pay no extra latency. The answer is still written in the user's language.
- **Follow-up questions.** Short or pronoun-led follow-ups ("what is the punishment for it?") are retrieved together with the previous question; the generator also sees the last six chat turns.

### Alternatives considered

- **Reranking (cross-encoder or LLM).** The model already sees the top 8 provisions, so a reranker can only help by promoting relevant provisions sitting at ranks 9–20. That headroom was measured directly: a *perfect* reranker of the production top 20 would raise Hit@8 from 0.907 to at most 0.940 (+0.033) and Recall@8 from 0.818 to at most 0.885 (+0.067). Real rerankers recover part of that ceiling, while adding a model call to every question: an LLM reranker (implemented in [`rag/reranker.js`](rag/reranker.js), runnable with `evaluate.js rerank`) costs 1–30 s depending on the model and, on the free tier, 1 of only 20 daily requests; a local cross-encoder (e.g. `bge-reranker-base`, 280 M parameters) would add ~1 GB of RAM and seconds of CPU per query on a small server. Not worth it at this recall; worth revisiting with a paid key.
- **HyDE / multi-query expansion** (have an LLM write a hypothetical answer or several paraphrases and retrieve with those). Both add an LLM call to every question, and HyDE in particular invites the model to write plausible-but-wrong section numbers into the query, the exact failure this project exists to remove. Citation routing and translation solve the measured failures more cheaply.
- **Metadata filters chosen by an LLM** ("restrict to criminal law"): act scoping does this deterministically when the user names an Act, without a model call.

---

## 8. Old law ↔ new law cross-reference

Code: [`rag/ingest/crossref.js`](rag/ingest/crossref.js); output `rag/index/crossref.json`. The 2023 codes mostly re-enact the old provisions, often with identical headings, so each IPC, CrPC and Evidence Act section is matched to its BNS, BNSS or BSA counterpart from the official texts themselves:

- similarity = 0.6 × TF-IDF cosine of the provision bodies + 0.4 × heading word overlap, compared against every *part* of the new provisions (so IPC 420 can match the sub-section of BNS 318 that re-enacts it);
- identical headings win ("Punishment for murder" → BNS 103), choosing the most similar body when several share a heading (the BNSS has two sections titled "Definitions");
- the old codes split "Theft" (IPC 378) and "Punishment for theft" (IPC 379) where the BNS merged them (BNS 303), so an unmatched "Punishment for X" inherits the counterpart of "X".

1,146 old provisions are linked. Against 81 well-established pairs (rag/eval/crossref-gold.json) it finds **79 (97.5%) with no wrong target**; the two misses are substantive rewrites (IPC 124A sedition → BNS 152, and IEA 26, now a clause of BSA 23). A random audit of 25 links found 24 correct (IPC 440 "mischief after preparation…" was matched to BNS 307 "theft after preparation…"). The map feeds citation routing and counterpart expansion.

---

## 9. Answer generation

Code: [`rag/generator.js`](rag/generator.js).

- **Model:** `gemini-3-flash-preview` with `thinkingLevel: 'low'`, temperature 0.2. With default thinking the Gemini 3.x models took 6–70 s for a one-word reply; low thinking answers a grounded question in about 2–4 s.
- **Fallback chain.** The free tier allows only about 20 requests per day per Gemini model (measured: `gemini-2.5-flash` returned `GenerateRequestsPerDayPerProjectPerModel-FreeTier, limit 20`). When a model is overloaded or out of quota, the answer is retried on `gemini-2.5-flash`, then on `gemma-4-26b-a4b-it` (served by the same API with a separate quota; slower, ~20–40 s), so the site degrades in speed instead of failing. The summarizer uses the same chain. **For real traffic, enable billing on the key.**
- **The prompt makes grounding the rule, not a suggestion:** use only the numbered sources; cite every legal statement as `[n]`; never mention a section, penalty or case that is not in the sources, even a well-known one; if the sources do not answer the question, say so and stop; explain which code applies when both old and new appear (1 July 2024); decline non-Indian-law questions; answer in the user's language; Markdown with a direct answer first; one-line disclaimer.
- **Each source is passed with its act, status (in force / repealed and from when), chapter and full text.**
- **Rendering.** The answer is converted to HTML on the server (`marked` → `sanitize-html`); `[n]` markers become clickable citations that highlight the matching source card, and each card opens the official PDF at the cited page (`/library/<act>.pdf#page=N`). Rendering on the server fixed the old bug where raw `**` reached the page (an unpinned `marked` CDN script and Markdown parsed out of HTML-escaped text) and removed an XSS hole where message text was inserted with `innerHTML`.

---

## 10. Evaluation

### 10.1 Dataset

[`rag/eval/dataset.json`](rag/eval/dataset.json): 156 questions written for this project and labelled with every provision that answers them (old and new codes both count).

| Type | Count | Example |
|---|---:|---|
| Layman | 111 | "The police refused to register my FIR. What can I do?" → BNSS 173, 175; CrPC 154, 156 |
| Citation | 20 | "Offence u/s 304B IPC" → IPC 304B |
| Old → new | 10 | "What replaced Section 65B of the Evidence Act?" → BSA 63, IEA 65B |
| Hinglish | 10 | "kya beti ka pita ki property mein barabar hissa hai?" → HSA 6 |
| Out of scope | 5 | "What are California's tenant eviction rules?" (generation only) |

Every label was checked against the parsed headings (`npm run rag:labels` prints the heading behind each one); all 151 in-scope questions resolve to real provisions. Questions cover all seven areas and 40 Acts. Knob tuning used only the dev half (assigned by a hash of the question id) and is reported on the test half.

### 10.2 Metrics

- **Hit@k**: a labelled provision is among the top k (k = 8 is what the model sees).
- **Recall@8**: share of the labelled provisions in the top 8.
- **MRR@10**: 1 / rank of the first relevant provision.
- **nDCG@10**: rank-weighted relevance, normalised by the best possible ranking.
- Relevance is judged per provision: several parts of one long section count once.
- **Generation** (§10.4): correctness graded 1–5 by an LLM judge with the *full official text of the labelled provisions* as the reference, and faithfulness graded against exactly the sources the answer was given; plus mechanical checks: does the answer name a labelled provision, does it cite the current criminal code, does it decline off-topic requests, and are any cited section numbers absent from the Act they are attributed to.

### 10.3 Retrieval results

All 151 in-scope questions, top 10 provisions per question:

| Retriever | Hit@1 | Hit@3 | Hit@8 | Recall@8 | MRR@10 | nDCG@10 |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 0.351 | 0.556 | 0.675 | 0.590 | 0.472 | 0.474 |
| Dense · bge-small | 0.490 | 0.702 | 0.788 | 0.703 | 0.602 | 0.601 |
| Hybrid RRF · bge-small | 0.483 | 0.656 | 0.821 | 0.723 | 0.594 | 0.603 |
| Hybrid RRF + citations · bge-small | 0.616 | 0.735 | 0.848 | 0.768 | 0.693 | 0.691 |
| **Full pipeline · bge-small (production)** | **0.636** | **0.801** | **0.901** | **0.814** | **0.728** | **0.728** |
| Full pipeline · bge-base | 0.616 | 0.788 | 0.894 | 0.808 | 0.714 | 0.719 |
| Full pipeline · multilingual-e5-small | 0.576 | 0.722 | 0.848 | 0.771 | 0.669 | 0.682 |

Production pipeline by question type (nDCG@10 / Recall@8): layman 0.688 / 0.798, citation 1.000 / 1.000, old→new 0.938 / 0.917, Hinglish 0.417 / 0.528.

Reading the headline: for **9 questions in 10, a labelled provision is among the 8 the model sees** (Hit@8 0.901), and on average 81% of all labelled provisions are (Recall@8). The 15 misses are almost all **vocabulary gaps between everyday and statutory language**: people say "anticipatory bail", the statute says "bail to person apprehending arrest" (BNSS 482); "WhatsApp chats as evidence" is "admissibility of electronic records" (BSA 63); "President's rule" is "failure of constitutional machinery in States" (Art. 356); "bail as a matter of right" is "in what cases bail to be taken" (BNSS 478). A small lay-term → statutory-term glossary is the obvious next step (§11); it was deliberately not added here because the evaluation questions would have shaped it.

### 10.4 Generation results: RAG vs the previous CourtClerk

**Setup.** 37 questions (14 layman, 4 citation, 7 old→new, 7 Hinglish, 5 out of scope), each answered twice: by the RAG pipeline and by the original prompt-only CourtClerk prompt (`services/geminiService.js`). Both sides use the same model, so the only difference is retrieval. A judge model grades each answer's correctness against the **full official text of the labelled provisions**, and the RAG answer's faithfulness against **exactly the sources it was given**.

The intended setup was the production model, `gemini-3-flash-preview`, judged by `gemini-2.5-flash`. The evaluation needs ~190 calls, and the key's free tier allows about 20 requests per day per Gemini model, so both generation and judging used `gemma-4-26b-a4b-it` (same API, separate quota). Because the judge is also the generator, any self-preference applies equally to both sides; absolute scores should be read with that in mind, the comparison less so. Hinglish questions use the translations made by the production translator in the retrieval stage (`rag/eval/results/rewrites.json`).

| | RAG (CourtClerk now) | Baseline (old prompt-only app) |
|---|---:|---:|
| Correctness vs the official text (1–5) | **4.66** | **4.66** |
| Answers scored 4 or 5 | 91% | 100% |
| Cites the current code (BNS/BNSS/BSA) where it applies (16 questions) | **75%** | 56% |
| Off-topic requests declined | **100%** | 80% |
| Every legal claim supported by the cited sources | **94%** (faithfulness 4.94/5) | not checkable: no sources |
| Names one of the labelled provisions | 66% | **88%** |
| Average length | **287 words** | 711 words |
| Generation time (Gemma; Gemini Flash is ~10× faster) | **27 s** | 43 s |

| Correctness by type (RAG / baseline) | layman (14) | citation (4) | old→new (7) | Hinglish (7) |
|---|---:|---:|---:|---:|
| | **4.93** / 4.64 | **5.00** / 4.50 | 4.57 / **5.00** | 4.00 / **4.43** |

**Reading it honestly.**

- **Overall, a tie on correctness.** The baseline model knows well-known provisions (murder, 498A, Article 21) from training. Where it is weak, retrieval helps: everyday-language questions (+0.29) and explicit citations (+0.50).
- **The two categories where RAG loses** trace to known retrieval gaps, not the generator. On old→new, it is one question: the cross-reference has no link for sedition (IPC 124A → BNS 152, §8), so the answer named the wrong BNS section. On Hinglish, "company ne do mahine se salary nahi di" never retrieved Code on Wages s.17, and the model correctly said its sources did not cover the question. The fix is retrieval (glossary, §11), not prompting.
- **What correctness does not show is what RAG is for.** Every RAG answer can be checked against the official text it cites, and 94% are fully supported by it. It points to the law in force (BNS/BNSS/BSA) more often. It refuses off-topic requests and does not fill gaps from memory. It answers in 2.5× fewer words. The baseline's answers read well but cannot be verified by the user. "Names a labelled provision" favours the baseline partly because its answers are long and list many sections.
- **Hallucinated section numbers.** The citation checker flagged none in RAG answers and four in baseline answers. On manual inspection all four were real sections mentioned next to a different Act ("Section 498A" beside "CrPC"), so this is reported as a detector limitation, not as a baseline failure.
- **The prompt was revised once, and both runs are reported.** In run 1 (in `results.txt`), RAG scored 4.09 vs 4.63, mainly because the model refused questions whose sources answered only part of them, treated one Hinglish question as off-topic, and once returned an empty reply. The fixes were general: allow partial answers and say what is missing, state that Hindi/Hinglish legal questions are in scope, and treat an empty reply as a failure that moves to the next model. They were then re-measured on the same questions. Run 1's Hinglish answers also suffered from translation timeouts specific to the evaluation model.

### 10.5 Latency and footprint

Measured on the development laptop (Ryzen 5 5600H) with the production configuration:

| Stage | Time |
|---|---|
| Retrieval, including on-device query embedding | 15 ms median, 40 ms p95 |
| Hinglish translation (only for Hindi/Hinglish questions) | ~0.5–1 s (`gemini-2.5-flash-lite`) |
| Answer generation, `gemini-3-flash-preview` (low thinking) | 2–4 s |
| Answer generation, `gemma-4-26b-a4b-it` (last fallback) | 20–40 s |
| Server start: load index + BM25 + model | ~2 s (model ready in ~0.5 s once cached) |

| Resource | Size |
|---|---|
| Node process, everything loaded | ~230 MB resident (fits a 512 MB instance) |
| `rag/index/` committed to git (chunks, cross-reference, int8 vectors) | 11.3 + 0.2 + 3.2 MB |
| bge-small model weights, downloaded on first start | ~35 MB |
| Official PDFs in `docs/` | 36 MB |

Retrieval is effectively free next to generation; the user-visible wait is the LLM.

---

## 11. Limitations and next steps

- **Central Acts only.** State amendments, rules, notifications and case law are not indexed; a question that turns on a Supreme Court ruling gets the statute plus an honest "the statutes do not cover this".
- **Statute text is not legal advice.** Grounding prevents invented citations, but the model can still misapply a correct provision to a user's facts.
- **Everyday vs statutory vocabulary** causes most retrieval misses (§10.3). A curated glossary ("anticipatory bail" → "apprehending arrest", "President's rule" → "failure of constitutional machinery") used to expand BM25 queries should be built from real user questions, not the evaluation set.
- **Hinglish** still trails English (nDCG@10 0.417 vs 0.688 for layman questions) and costs one extra API call.
- **Evaluation size.** 151 labelled questions written by one author; differences under about 0.02 nDCG are within noise. Adding questions from real (anonymised) user logs would be the most valuable next step.
- **Gemini embeddings** could not be benchmarked on the free tier; with a paid key, `RAG_EMBED_MODEL=gemini-embedding-2 npm run rag:build && npm run rag:eval` compares them on the same set.
- **Keeping the corpus current:** amendments require `npm run docs:fetch -- --force && npm run rag:build`; the content-hash embedding cache re-embeds only changed provisions.

---

## 12. Reproducing everything

```bash
npm install
npm run docs:fetch     # 40 official PDFs into docs/ (the Constitution's server may refuse scripts; see the manifest URL)
npm run rag:build      # parse, chunk, cross-reference, embed (bge-small: ~7 min on a 6-core laptop CPU)
npm run rag:labels     # show the provision behind every evaluation label
npm run rag:eval       # retrieval, ablation and chunking stages (no API cost), then writes results.txt
npm run rag:eval:generation   # RAG vs prompt-only answers, judged (~190 Gemma API calls, ~40 min)

# individual stages
node rag/eval/evaluate.js retrieval --models local:Xenova/bge-small-en-v1.5,local:Xenova/bge-base-en-v1.5
node rag/eval/evaluate.js rerank --model local:Xenova/bge-small-en-v1.5   # needs a reranker quota
node rag/eval/evaluate.js report
```

The benchmark models' vectors are not committed (only bge-small's); build them with
`node scripts/build-index.js --skip-parse --models local:Xenova/bge-base-en-v1.5,…`.
