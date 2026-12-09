# YTubeTalk

YTubeTalk is a Retrieval-Augmented Generation (RAG) prototype that lets you ask questions and get grounded answers strictly from a YouTube video's transcript — with clickable timestamp citations pointing back to the exact moment in the video.

The project is built as a **progressive series of notebooks**, each one adding a layer of RAG sophistication on top of the last. The goal is to document the journey from a naive baseline to an industry-standard retrieval pipeline, so anyone can follow along and understand *why* each upgrade matters.

---

## Repository Structure

```
YTubeTalk/
├── 01_rag_baseline.ipynb          # v0.1 — Naive end-to-end RAG (FAISS k=3)
├── 02_rag_smart_chunking.ipynb    # v0.2 — Timestamped chunking + Hybrid retrieval + Reranking
└── README.md
```

Each notebook is **self-contained** — you can run it top-to-bottom without needing the others. Later notebooks build on earlier concepts but re-define all helpers so they stand alone.

---

## Notebook Series

### 📓 `01_rag_baseline.ipynb` — v0.1 Baseline

The simplest possible end-to-end RAG pipeline. Establishes the core loop: **ingest → chunk → embed → retrieve → generate**.

- **Transcript ingestion** via `youtube-transcript-api` (by `video_id`)
- **Naive text splitting** with LangChain's `RecursiveCharacterTextSplitter` (`chunk_size=1000`, `chunk_overlap=200`)
- **Dense embeddings** via `sentence-transformers/all-MiniLM-L6-v2`
- **FAISS** in-memory vector store with plain similarity search (`k=3`)
- **Grounded generation** via an LCEL chain: `RunnableParallel` + context-restricted prompt + Google Gemini + `StrOutputParser`

**What it teaches:** the minimum viable RAG pipeline, and where it breaks down (dense-only blind spots, overlap clutter, no citations).

---

### 📓 `02_rag_smart_chunking.ipynb` — v0.2 Smart Chunking + Hybrid Retrieval + Reranking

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
| **LLM** | Google Gemini (`gemini-3.5-flash-lite` via `langchain-google-genai`) |
| **Output parsing** | LangChain `StrOutputParser` |

---

## Getting Started

### 1. Clone the repo

```bash
git clone https://github.com/<your-username>/YTubeTalk.git
cd YTubeTalk
```

### 2. Install dependencies

```bash
pip install youtube-transcript-api \
            langchain-core langchain-community langchain-text-splitters \
            langchain-huggingface langchain-google-genai \
            sentence-transformers faiss-cpu rank_bm25
```

> 💡 **Tip:** Use a virtual environment (`.venv`) to keep dependencies isolated.

### 3. Set your Google API key

```bash
export GOOGLE_API_KEY="your_api_key_here"
```

Get a key from [Google AI Studio](https://aistudio.google.com/app/apikey).

### 4. Run a notebook

Open either notebook in Jupyter, set a target `video_id` (or paste any YouTube URL), and run the cells sequentially.

```python
url = "https://www.youtube.com/watch?v=<ANY_VIDEO_ID>"
video_id, segments = fetch_transcript_segments(url)
```

---

## Design Principles

- **Grounded, not generative** — the LLM answers *only* from retrieved transcript context, never from its own knowledge.
- **Self-citing chunks** — timestamps are embedded *inside* the chunk text (`[MM:SS]`) so the model can quote them in answers, not just metadata.
- **Whole-segment chunking** — never split a caption mid-sentence; overlap is quantized to segment boundaries.
- **Two-stage retrieval** — broad recall (hybrid) first, high precision (cross-encoder) second.
- **Local-first** — embeddings and reranker run locally on CPU; only the final generation step calls a cloud LLM.

---

## Roadmap

- [x] **v0.1** — Baseline end-to-end RAG: ingestion → naive chunking → FAISS → Gemini
- [x] **v0.2** — Timestamp-aware smart chunking + Hybrid (BM25 + FAISS MMR) + Cross-Encoder reranking
- [ ] **v0.3** — Refactor notebook pipeline into a modular Python package (`ytubetalk/`)
- [ ] **v0.4** — Interactive UI (Streamlit web app and/or Chrome extension)
- [ ] **v0.5** — Conversational chat history + clickable timestamp citations in the UI
- [ ] **v0.6** — Retrieval quality evaluation with a labeled query set; benchmark alternative rerankers (`BAAI/bge-reranker-base`, `FlashrankRerank`)

---

## Acknowledgements

Built on the shoulders of:
- [LangChain](https://github.com/langchain-ai/langchain) for the RAG orchestration primitives
- [youtube-transcript-api](https://github.com/jdepoix/youtube-transcript-api) for reliable transcript access
- [sentence-transformers](https://github.com/UKPLab/sentence-transformers) for local embeddings and cross-encoders
- [FAISS](https://github.com/facebookresearch/faiss) for fast dense similarity search
