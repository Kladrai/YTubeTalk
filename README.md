# YTubeTalk

YTubeTalk is a Retrieval-Augmented Generation (RAG) prototype that allows you to ask questions and get grounded answers strictly from a YouTube video's transcript.

## Current Implementation (v0.1 Prototype)

The initial prototype is implemented in a Jupyter Notebook and covers a complete end-to-end RAG pipeline:

1. **Transcript Ingestion:** Fetches video transcripts by `video_id` using `youtube-transcript-api` with basic handling for disabled transcripts.
2. **Text Splitting:** Splits the raw transcript into overlapping chunks (`chunk_size=1000`, `chunk_overlap=200`) using LangChain's `RecursiveCharacterTextSplitter`.
3. **Embeddings & Vector Store:** Generates dense vector embeddings locally using HuggingFace (`sentence-transformers/all-MiniLM-L6-v2`) and indexes them in an in-memory `FAISS` vector store.
4. **Retrieval:** Performs top-k similarity search (`k=3`) against the FAISS index to fetch relevant transcript segments for a user query.
5. **Grounded Generation (LCEL Chain):** Combines `RunnableParallel`, a context-restricted `PromptTemplate`, Google Gemini (`gemini-3.5-flash-lite` via `ChatGoogleGenerativeAI`), and `StrOutputParser` to answer questions strictly based on the retrieved transcript context.

## Tech Stack

- **Python** & **Jupyter Notebook**
- **LangChain** (`langchain-core`, `langchain-community`, `langchain-text-splitters`)
- **YouTube Transcript API** (`youtube-transcript-api`)
- **Embeddings:** `langchain-huggingface` (`sentence-transformers/all-MiniLM-L6-v2`)
- **Vector Store:** `FAISS` (`faiss-cpu`)
- **LLM:** Google Gemini (`langchain-google-genai`)

## Getting Started

1. **Install dependencies:**

   ```bash
   pip install youtube-transcript-api langchain-core langchain-community langchain-text-splitters langchain-huggingface langchain-google-genai sentence-transformers faiss-cpu
   ```

2. **Set your Google API Key:**

   ```bash
   export GOOGLE_API_KEY="your_api_key_here"
   ```

3. **Run the notebook:**

   Open the prototype notebook in Jupyter, set the target `video_id`, and run the cells sequentially to index the transcript and query the chain.

## Future Scope

- Refactor the notebook pipeline into a modular Python package.
- Build an interactive user interface (Streamlit web app and/or Google Chrome extension).
- Add conversational chat history and timestamp citations in responses.