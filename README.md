# YTubeTalk

YTubeTalk is a Retrieval-Augmented Generation (RAG) prototype that lets you have a natural conversation about any YouTube video and get grounded answers strictly from its transcript — with verifiable, structured timestamp citations pointing back to the exact moment in the video.

The project is built as a progressive series of notebooks, each one adding a layer of RAG sophistication on top of the last. The goal is to document the journey from a naive baseline to a production-style conversational retrieval pipeline, so anyone can follow along and understand why each upgrade matters.

## Repository Structure

```
YTubeTalk/
├── notebooks/
│   ├── 01_rag_baseline.ipynb          # v0.1 — Naive end-to-end RAG (FAISS k=3)
│   ├── 02_rag_smart_chunking.ipynb    # v0.2 — Timestamped chunking + Hybrid retrieval + Reranking
│   ├── 03_conversational_rag.ipynb    # v0.3 — History-aware query rewriting + multi-turn chat
│   └── 04_guardrails.ipynb            # v0.4 — Relevance guardrail + structured citations + summaries
├── .gitignore
├── requirements.txt
└── README.md
```

Each notebook is self-contained — you can run it top-to-bottom without needing the others. Later notebooks build on earlier concepts but re-define all helpers so they stand alone. All notebooks work with any YouTube video ID or URL.

## Notebook Series

### 📓 notebooks/01_rag_baseline.ipynb — v0.1 Baseline

The simplest possible end-to-end RAG pipeline. Establishes the core loop: ingest → chunk → embed → retrieve → generate.

- Transcript ingestion via `youtube-transcript-api` (by `video_id`)
- Naive text splitting with LangChain's `RecursiveCharacterTextSplitter` (`chunk_size=1000`, `chunk_overlap=200`)
- Dense embeddings via `sentence-transformers/all-MiniLM-L6-v2`
- FAISS in-memory vector store with plain similarity search (`k=3`)
- Grounded generation via an LCEL chain: `RunnableParallel` + context-restricted prompt + Google Gemini + `StrOutputParser`

**What it teaches:** the minimum viable RAG pipeline, and where it breaks down (dense-only blind spots, overlap clutter, no citations).

### 📓 notebooks/02_rag_smart_chunking.ipynb — v0.2 Smart Chunking + Hybrid Retrieval + Reranking

A ground-up rework of the retrieval layer, driven by real failures observed in v0.1 (mistranscribed names, missed exact matches, redundant chunks).

**Ingestion & chunking upgrades:**

- Robust URL/ID parsing — accepts any YouTube URL format (`youtu.be`, `/watch?v=`, `/embed/`, `/shorts/`, `/live/`) or a raw ID
- Three-tier language fallback — manual captions → auto-generated → translate any available language to English
- Caption cleaning — strips `[Music]`, `[Applause]`, `>>` speaker markers, collapses whitespace
- Timestamp-aware smart chunking — packs whole caption segments (never splits mid-sentence) into overlapping chunks, embeds periodic inline `[MM:SS]` anchors every ~30s, and attaches rich metadata (`start_seconds`, `end_seconds`, `source_url` with jump link)

**Two-stage retrieval (industry-standard pattern):**

**Stage 1 — Hybrid recall:**
- Dense: FAISS with MMR (`k=10`, `fetch_k=25`, `lambda_mult=0.7`) to avoid redundant overlapping chunks
- Sparse: BM25 (`k=10`) to catch exact names, acronyms, years, and caption typos
- Fused via Reciprocal Rank Fusion in a custom `HybridRerankRetriever` (subclasses `BaseRetriever`)

**Stage 2 — Cross-Encoder rerank:**
- Local `cross-encoder/ms-marco-MiniLM-L-6-v2` scores each `(query, chunk)` pair with full attention
- Returns top `n=4` chunks, with `rerank_score` attached to metadata for debugging and confidence signals

**What it teaches:** why dense-only retrieval fails on transcripts, and how hybrid retrieval + cross-encoder reranking is the standard fix. Includes a side-by-side comparison cell showing v0.1 vs. v0.2 results on the same query.

### 📓 notebooks/03_conversational_rag.ipynb — v0.3 Conversational Query Rewriting + Chat Memory

Turns the stateless pipeline into a multi-turn chatbot that remembers previous questions and resolves pronouns — without polluting the retriever with raw chat history.

**The problem it solves:** a pronoun-heavy follow-up (e.g., "What happened to the rest of his team?") has no keyword from the previous turn for BM25, and only a weak semantic signal for FAISS. Feeding raw history into the retriever ruins BM25 and cross-encoder scores with noise from older turns.

**The solution — a history-aware query rewriter in front of the retriever:**

- **Zero-cost turn 1:** a `RunnableBranch` skips the rewrite LLM call entirely when `chat_history` is empty (saves latency and tokens on the first question)
- **Standalone query on later turns:** a fast, deterministic Gemini prompt rewrites pronoun-heavy follow-ups into self-contained search queries, then feeds that into `HybridRerankRetriever`
- **Natural answers with memory:** the QA prompt receives `chat_history` + `retrieved_context` + the original question, so the conversation feels natural while staying 100% grounded in the transcript
- **Phonetic-quirk resilience:** a system-prompt rule explicitly tells Gemini how to interpret auto-caption misspellings and phonetic spelling quirks in context
- **Sliding-window memory:** an `ask_video(question, max_history_turns=4)` helper keeps only the last N turns, preventing token bloat in long sessions
- **Full observability:** the pipeline is assembled with `RunnablePassthrough.assign(...)` chaining, so every call returns a dict containing `standalone_query`, `retrieved_docs`, and `answer` — making debugging, UI source-card rendering, and RAGAS evaluation much easier

**What it teaches:** how production conversational RAG systems add memory — by rewriting queries, not by stuffing history into retrieval — and how to build a chain that is fully inspectable at every step.

### 📓 notebooks/04_guardrails.ipynb — v0.4 Relevance Guardrail + Structured Citations + Whole-Video Summaries

Takes the conversational pipeline and adds the three missing pieces that make it production-trustworthy: a relevance guardrail, structured citations, and a summary route.

**1. Relevance guardrail (abstain without an LLM call)**

`HybridRerankRetriever` gains a `min_rerank_score` field (default `0.0`, tunable, or `None` to disable). After cross-encoder scoring, any chunk below the threshold is filtered out. If no chunks survive, the pipeline abstains before calling the LLM — no wasted tokens, no hallucinated answer.

**2. Structured citations via Pydantic**

The LLM no longer returns free-text timestamps. It returns a structured `VideoAnswer`:

```python
class VideoAnswer(BaseModel):
    answer: str
    citation_ids: List[str]   # e.g. ["S1", "S4"]
    abstained: bool
```

Excerpts are labeled `[S1]`, `[S2]`, … before being sent to the LLM. A `citation_map` (label → Document) is built at query time. The LLM picks labels; the code renders timestamps and URLs from your own chunk metadata — so citations are always accurate and never hallucinated.

**3. Defense-in-depth abstention**

The system enforces a hard policy in code, not just in the prompt:

- If the LLM says it didn't abstain but cites zero valid IDs → the answer is overridden to an abstention.
- If the LLM abstains → any stray citation IDs are cleared.
- Hallucinated labels (e.g., `S99`) are dropped by a `valid_ids` filter before rendering.

**4. Whole-video summaries**

A regex-based `is_global_summary_question()` detector routes "Summarize this video" to a timeline sampling path instead of semantic retrieval. `select_timeline_samples()` picks ~8 chunks evenly spaced across the full transcript (`chunk_index` positions), so the summary covers beginning, middle, and end — with the prompt instructed to say it's a representative sample, not a full review.

**5. Explicit routing + full audit trail**

Every `ask_video()` call returns a dict with `route` (which path was taken), `standalone_query`, `answer`, `citations`, and `abstained` — ideal for debugging, evaluation, and UI rendering. A `reset_chat()` helper clears conversation history between runs.

**Verified behaviors (from the notebook smoke tests):**

| Question | Route | Behavior |
|---|---|---|
| "Summarize this video" | Timeline sampling | Synthesizes ~8 evenly spaced excerpts in order |
| "Who is the main character and how did they survive?" | Hybrid retrieval + guardrail | Grounded answer with structured S* citations |
| "What was the sample they were trying to steal?" | Hybrid retrieval + guardrail | Rewriter resolves the pronoun; concise cited answer |
| "What is the Riemann hypothesis?" | Hybrid retrieval + guardrail | Guardrail returns nothing → abstains without an LLM call |

**What it teaches:** how to make RAG citations verifiable (let the LLM pick, let the code render), how to enforce abstention structurally instead of hoping the prompt works, and how to handle "global" questions that semantic retrieval fundamentally can't serve.

## Tech Stack

| Layer | Tool |
|---|---|
| Language / Runtime | Python 3.11, Jupyter Notebook |
| Orchestration | LangChain (`langchain-core`, `langchain-community`, `langchain-text-splitters`) |
| Transcript source | `youtube-transcript-api` |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (via `langchain-huggingface`) |
| Dense vector store | FAISS (`faiss-cpu`) with MMR search |
| Sparse retrieval | `BM25Retriever` (`rank_bm25`) |
| Reranker | `sentence-transformers` CrossEncoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) |
| LLM | Google Gemini (`gemini-3.5-flash-lite` via `langchain-google-genai`) |
| Structured output | Pydantic `BaseModel` + `llm.with_structured_output(...)` |
| Output parsing | LangChain `StrOutputParser` (for the query rewriter) |
| Conversation primitives | `RunnableBranch`, `RunnableLambda`, `RunnablePassthrough.assign`, `MessagesPlaceholder` |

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

💡 **Tip:** Use a virtual environment (`.venv`) to keep dependencies isolated.

### 3. Set your Google API key

Create a `.env` file in the repo root:

```
GOOGLE_API_KEY=your_api_key_here
```

Get a key from [Google AI Studio](https://aistudio.google.com/). (The notebooks call `load_dotenv()`.)

### 4. Run a notebook

Open any notebook in `notebooks/` in Jupyter, set a target `video_id` (or paste any YouTube URL), and run the cells sequentially.

```python
url = "https://www.youtube.com/watch?v=<ANY_VIDEO_ID>"
video_id, segments = fetch_transcript_segments(url)
```

For the conversational and guardrail notebooks, use the `ask_video()` helper:

```python
reset_chat()

ask_video("Summarize this video.")
ask_video("Who is the main character and what happened to them?")
ask_video("What is the Riemann hypothesis?")   # out-of-scope → abstains
```

## Design Principles

- **Grounded, not generative** — the LLM answers only from retrieved transcript context, never from its own knowledge.
- **Let the LLM pick, let the code render** — the LLM selects excerpt IDs (`S1`, `S2`, …); the code maps those IDs to timestamps and URLs from trusted metadata. Citations can't be hallucinated.
- **Abstain structurally, not just by prompt** — an empty retrieval or a citation-less answer is overridden to an abstention in code, not left to the model's goodwill.
- **Self-citing chunks** — timestamps are embedded inside the chunk text (`[MM:SS]`) so the model can quote them in prose, not just metadata.
- **Whole-segment chunking** — never split a caption mid-sentence; overlap is quantized to segment boundaries.
- **Two-stage retrieval** — broad recall (hybrid) first, high precision (cross-encoder) second.
- **Rewrite, don't stuff** — conversational memory lives in a query rewriter, not in the retriever input.
- **Route explicitly** — summary questions take a different path than factual questions; the `route` field makes this visible.
- **Local-first** — embeddings and reranker run locally on CPU; only generation, rewriting, and structured-output calls hit the cloud LLM.
- **Observable by construction** — every call returns `standalone_query`, `retrieved_docs`, `route`, `citations`, and `abstained` for debugging and UI rendering.

## Roadmap

- [x] **v0.1** — Baseline end-to-end RAG: ingestion → naive chunking → FAISS → Gemini
- [x] **v0.2** — Timestamp-aware smart chunking + Hybrid (BM25 + FAISS MMR) + Cross-Encoder reranking
- [x] **v0.3** — Conversational query rewriting + sliding-window chat memory + multi-turn grounded answers
- [x] **v0.4** — Relevance guardrail + structured S* citations + whole-video summary route + code-enforced abstention
- [ ] **v0.5** — Refactor notebook pipeline into a modular Python package (`ytubetalk/`) with a clean public API
- [ ] **v0.6** — Contextual chunk enrichment: prepend generated section headers to chunks before embedding; small-to-big retrieval (score small chunks, expand to parent segment before generation)
- [ ] **v0.7** — Calibrated relevance guardrail: replace the raw `min_rerank_score` threshold with a lightweight classifier over retrieval features (top-1 score, score gap, BM25 score, chunk length); add a borderline LLM-judge fallback path
- [ ] **v0.8** — Multi-video / playlist support: per-video namespacing, `(video_id, start_seconds)` citations, cross-video comparison queries
- [ ] **v0.9** — Claim-level inline citations: structured output returns `(claim, citation_ids)` pairs and renders citations per claim rather than at the end; add an NLI-based faithfulness check on cited claims
- [ ] **v1.0** — Interactive UI (Streamlit web app and/or Chrome extension) with clickable "Jump to 01:22:01" citation cards, streaming answers, and progressive citation rendering

## Known Limitations

- **`min_rerank_score` is not a universal threshold.** Cross-encoder scores are not calibrated confidence. `0.0` is a starting point, not a truth. Different queries and models produce different score distributions. Tune it against your own relevant/irrelevant question set, or set it to `None` to disable the guardrail. A proper calibrated guardrail is planned for v0.7.
- **Answer verbosity on multi-part questions.** The model sometimes volunteers related details that aren't strictly required by the question. Prompt tightening is ongoing; v0.9's claim-level schema should help constrain output.
- **Summary route is a representative sample.** Timeline sampling covers ~8 chunks across the video, not every chunk. The prompt instructs the model to say so, but a long video's summary is inherently lossy. A map-reduce summarization strategy over all chunks is a possible future upgrade.
- **Regex-based summary detection is heuristic.** `is_global_summary_question()` matches a known set of phrasings; unusual summary requests (e.g., "give me the gist") may slip through to semantic retrieval. The pattern list is easy to extend.
- **Single-video scope.** Each notebook indexes one video at a time. Multi-video retrieval (and per-video citation disambiguation) is out of scope for the current notebooks and is planned for v0.8.
- **Prompt injection via transcript.** A video's captions can contain adversarial instructions. A mitigation (system-prompt rule + lightweight injection classifier on retrieved chunks) is not yet implemented.

## Acknowledgements

Built on the shoulders of:

- [LangChain](https://github.com/langchain-ai/langchain) for the RAG orchestration primitives and LCEL
- [youtube-transcript-api](https://github.com/jdepoix/youtube-transcript-api) for reliable transcript access
- [sentence-transformers](https://github.com/UKPLab/sentence-transformers) for local embeddings and cross-encoders
- [FAISS](https://github.com/facebookresearch/faiss) for fast dense similarity search
- [Pydantic](https://github.com/pydantic/pydantic) for structured output schemas
