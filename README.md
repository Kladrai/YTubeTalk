# YTubeTalk

YTubeTalk is a Retrieval-Augmented Generation (RAG) prototype that lets you have a natural conversation about **any YouTube video** and get grounded answers strictly from its transcript — with clickable timestamp citations pointing back to the exact moment in the video.

The project is built as a **progressive series of notebooks**, each one adding a layer of RAG sophistication on top of the last. The goal is to document the journey from a naive baseline to an industry-standard conversational retrieval pipeline, so anyone can follow along and understand *why* each upgrade matters.

---

## Repository Structure

```
YTubeTalk/
├── notebooks/
│   ├── 01_rag_baseline.ipynb          # v0.1 — Naive end-to-end RAG (FAISS k=3)
│   ├── 02_rag_smart_chunking.ipynb    # v0.2 — Timestamped chunking + Hybrid retrieval + Reranking
│   └── 03_conversational_rag.ipynb    # v0.3 — History-aware query rewriting + multi-turn chat
├── .gitignore
├── requirements.txt
└── README.md
```

Each notebook is **self-contained** — you can run it top-to-bottom without needing the others. Later notebooks build on earlier concepts but re-define all helpers so they stand alone. All notebooks work with **any YouTube video ID or URL**.

---

## Notebook Series

### 📓 `notebooks/01_rag_baseline.ipynb` — v0.1 Baseline

The simplest possible end-to-end RAG pipeline. Establishes the core loop: **ingest → chunk → embed → retrieve → generate**.

- **Transcript ingestion** via `youtube-transcript-api` (by `video_id`)
- **Naive text splitting** with LangChain's `RecursiveCharacterTextSplitter` (`chunk_size=1000`, `chunk_overlap=200`)
- **Dense embeddings** via `sentence-transformers/all-MiniLM-L6-v2`
- **FAISS** in-memory vector store with plain similarity search (`k=3`)
- **Grounded generation** via an LCEL chain: `RunnableParallel` + context-restricted prompt + Google Gemini + `StrOutputParser`

**What it teaches:** the minimum viable RAG pipeline, and where it breaks down (dense-only blind spots, overlap clutter, no citations).

---

### 📓 `notebooks/02_rag_smart_chunking.ipynb` — v0.2 Smart Chunking + Hybrid Retrieval + Reranking

A ground-up rework of the retrieval layer, driven by real failures observed in v0.1 (mistranscribed names, missed exact matches, redundant chunks).

**Ingestion & chunking upgrades:**
- **Robust URL/ID parsing** — accepts any YouTube URL format (`youtu.be`, `/watch?v=`, `/embed/`, `/shorts/`, `/live/`) or a raw ID
- **Three-tier language fallback** — manual captions → auto-generated → translate any available language to English
- **Caption cleaning** — strips `[Music]`, `[Applause]`, `>>` speaker markers, collapses whitespace
- **Timestamp-aware smart chunking** — packs **whole caption segments** (never splits mid-sentence) into overlapping chunks, embeds periodic inline `[MM:SS]` anchors every ~30s, and attaches rich metadata (`start_seconds`, `end_seconds`, `source_url` with jump link)

**Two-stage retrieval (industry-standard pattern):**
- **Stage 1 — Hybrid recall:**
  - Dense: FAISS with **MMR** (`k=10`, `fetch_k=25`, `lambda_mult=0.7`) to avoid redundant overlapping chunks
  - Sparse: **BM25** (`k=10`) to catch exact names, acronyms, years, and caption typos
  - Fused via **Reciprocal Rank Fusion** in a custom `HybridRerankRetriever` (subclasses `BaseRetriever`)
- **Stage 2 — Cross-Encoder rerank:**
  - Local `cross-encoder/ms-marco-MiniLM-L-6-v2` scores each `(query, chunk)` pair with full attention
  - Returns top `n=4` chunks, with `rerank_score` attached to metadata for debugging and confidence signals

**What it teaches:** why dense-only retrieval fails on transcripts, and how hybrid retrieval + cross-encoder reranking is the standard fix. Includes a side-by-side comparison cell showing v0.1 vs. v0.2 results on the same query.

---

### 📓 `notebooks/03_conversational_rag.ipynb` — v0.3 Conversational Query Rewriting + Chat Memory

Turns the stateless pipeline into a **multi-turn chatbot** that remembers previous questions and resolves pronouns — without polluting the retriever with raw chat history.

**The problem it solves:** a pronoun-heavy follow-up (e.g., *"What happened to the rest of his team?"*) has no keyword from the previous turn for BM25, and only a weak semantic signal for FAISS. Feeding raw history into the retriever ruins BM25 and cross-encoder scores with noise from older turns.

**The solution — a history-aware query rewriter in front of the retriever:**
- **Zero-cost turn 1:** a `RunnableBranch` skips the rewrite LLM call entirely when `chat_history` is empty (saves latency and tokens on the first question)
- **Standalone query on later turns:** a fast, deterministic Gemini prompt rewrites pronoun-heavy follow-ups into self-contained search queries, then feeds that into `HybridRerankRetriever`
- **Natural answers with memory:** the QA prompt receives `chat_history` + `retrieved_context` + the original question, so the conversation feels natural while staying 100% grounded in the transcript
- **Phonetic-quirk resilience:** a system-prompt rule explicitly tells Gemini how to interpret auto-caption misspellings and phonetic spelling quirks in context
- **Sliding-window memory:** an `ask_video(question, max_history_turns=4)` helper keeps only the last N turns, preventing token bloat in long sessions

**Full observability:** the pipeline is assembled with `RunnablePassthrough.assign(...)` chaining, so every call returns a dict containing `standalone_query`, `retrieved_docs`, and `answer` — making debugging, UI source-card rendering, and RAGAS evaluation much easier.

**Verified behaviors (from the notebook test cells):**

| Test | Expected behavior |
|---|---|
| First turn (empty history) | Rewrite is skipped; raw question goes straight to retrieval |
| Pronoun-heavy follow-up | Rewriter produces a standalone query; retrieval finds the right chunk |
| Follow-up requiring an earlier detail | Rewriter resolves the reference; concise cited answer |
| Out-of-scope question | Chain abstains cleanly: *"the retrieved transcript does not contain…"* |

**What it teaches:** how production conversational RAG systems add memory — by rewriting queries, not by stuffing history into retrieval — and how to build a chain that is fully inspectable at every step.

---

## Tech Stack

| Layer | Tool |
|---|---|
| **Language / Runtime** | Python 3.11, Jupyter Notebook |
| **Orchestration** | LangChain (`langchain-core`, `langchain-community`, `langchain-text-splitters`) |
| **Transcript source** | `youtube-transcript-api` |
| **Embeddings** | `sentence-transformers/all-MiniLM-L6-v2` (via `langchain-huggingface`) |
| **Dense vector store** | `FAISS` (`faiss-cpu`) with MMR search |
| **Sparse retrieval** | `BM25Retriever` (`rank_bm25`) |
| **Reranker** | `sentence-transformers` CrossEncoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) |
| **LLM** | Google Gemini (`gemini-2.5-flash` via `langchain-google-genai`) |
| **Output parsing** | LangChain `StrOutputParser` |
| **Conversation primitives** | `RunnableBranch`, `RunnableLambda`, `RunnablePassthrough.assign`, `MessagesPlaceholder` |

---

## Getting Started

### 1. Clone the repo

```bash
git clone https://github.com/<your-username>/YTubeTalk.git
cd YTubeTalk
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

> 💡 **Tip:** Use a virtual environment (`.venv`) to keep dependencies isolated.

### 3. Set your Google API key

```bash
export GOOGLE_API_KEY="your_api_key_here"
```

Get a key from [Google AI Studio](https://aistudio.google.com/app/apikey).

### 4. Run a notebook

Open any notebook in `notebooks/` in Jupyter, set a target `video_id` (or paste any YouTube URL), and run the cells sequentially.

```python
url = "https://www.youtube.com/watch?v=<ANY_VIDEO_ID>"
video_id, segments = fetch_transcript_segments(url)
```

For the conversational notebook, use the `ask_video()` helper to chat across turns:

```python
ask_video("<first question about the video>")
ask_video("<pronoun-heavy follow-up>")
```

---

## Design Principles

- **Grounded, not generative** — the LLM answers *only* from retrieved transcript context, never from its own knowledge.
- **Self-citing chunks** — timestamps are embedded *inside* the chunk text (`[MM:SS]`) so the model can quote them in answers, not just metadata.
- **Whole-segment chunking** — never split a caption mid-sentence; overlap is quantized to segment boundaries.
- **Two-stage retrieval** — broad recall (hybrid) first, high precision (cross-encoder) second.
- **Rewrite, don't stuff** — conversational memory lives in a query rewriter, not in the retriever input.
- **Local-first** — embeddings and reranker run locally on CPU; only the generation and rewrite steps call a cloud LLM.
- **Observable by construction** — `.assign(...)` chaining returns every intermediate artifact (`standalone_query`, `retrieved_docs`, `answer`) for debugging and UI rendering.

---

## Roadmap

- [x] **v0.1** — Baseline end-to-end RAG: ingestion → naive chunking → FAISS → Gemini
- [x] **v0.2** — Timestamp-aware smart chunking + Hybrid (BM25 + FAISS MMR) + Cross-Encoder reranking
- [x] **v0.3** — Conversational query rewriting + sliding-window chat memory + multi-turn grounded answers
- [ ] **v0.4** — Relevance guardrail + structured citations + handling "global/summary" questions (*"Summarize this video"*)
- [ ] **v0.5** — Automated evaluation benchmark (v0.1 vs. v0.2 vs. v0.3) with real metrics for this README
- [ ] **v0.6** — Refactor notebook pipeline into a modular Python package (`ytubetalk/`)
- [ ] **v0.7** — Interactive UI (Streamlit web app and/or Chrome extension) with clickable "Jump to 01:22:01" source chips
- [ ] **v0.8** — Retrieval quality evaluation with a labeled query set; benchmark alternative rerankers (`BAAI/bge-reranker-base`, `FlashrankRerank`)

---

## Known Limitations

- **Reranker scores are not calibrated confidence.** The `rerank_score` is useful for ranking and debugging, but it is **not** a universal cutoff — different queries and models produce different score distributions. A proper relevance guardrail is planned for v0.4.
- **Answer verbosity on multi-part questions.** The model sometimes volunteers related details that aren't strictly required. Prompt tightening and structured citations are planned for v0.4.
- **Citations assume retrieved-context grounding.** The QA prompt asks the model to cite timestamps, but the model could in principle cite a timestamp that wasn't in the retrieved excerpts. Verifying citations against `retrieved_docs` metadata is planned for v0.4.
- **First-turn-only guardrails.** The query rewriter and memory window are designed for conversational use; single-shot, non-conversational calls still work but skip the rewrite optimization path.

---

## Contributing

This is a learning-oriented prototype, but issues, suggestions, and pull requests are welcome. If you're following along with the notebooks, feel free to open an issue describing what worked (or didn't) on your setup.

---

## Acknowledgements

Built on the shoulders of:
- [LangChain](https://github.com/langchain-ai/langchain) for the RAG orchestration primitives and LCEL
- [youtube-transcript-api](https://github.com/jdepoix/youtube-transcript-api) for reliable transcript access
- [sentence-transformers](https://github.com/UKPLab/sentence-transformers) for local embeddings and cross-encoders
- [FAISS](https://github.com/facebookresearch/faiss) for fast dense similarity search
