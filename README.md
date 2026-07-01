# news-rag

A small, from-scratch **multi-document RAG** over news articles / web pages, with
**source citations**. Fully local stack:

- **LangChain** — orchestration (loaders, splitters, vector store, retrieval chain)
- **HuggingFace** `sentence-transformers` — local embeddings (`all-MiniLM-L6-v2`)
- **FAISS** — local vector store (persisted to `./store`)
- **Ollama** — local LLM for answer generation (default `llama3.2:3b`)
- **trafilatura** — clean article-text extraction from URLs

No API keys required. Everything runs on your machine.

## How RAG works here

```
URLs ──fetch──▶ clean text ──split──▶ chunks ──embed──▶ FAISS index
                                                            │
question ──embed──▶ similarity search ──▶ top-k chunks ─────┘
                                              │
                                              ▼
                          Ollama LLM  ──▶  answer + [n] citations
```

## Setup

```bash
uv sync                 # install deps into .venv
ollama pull llama3.2:3b # make sure the model is available
```

## Usage

Ingest one or more articles into the index:

```bash
uv run news-rag ingest https://example.com/article-1 https://example.com/article-2
# or from a file with one URL per line:
uv run news-rag ingest --file sources.txt
```

Ask questions across everything you've ingested:

```bash
uv run news-rag ask "What are the main points, and how do the sources differ?"
```

Inspect or reset the index:

```bash
uv run news-rag stats
uv run news-rag reset
```

## Configuration

Copy `.env.example` to `.env` to override defaults:

| Variable             | Default              | Meaning                          |
| -------------------- | -------------------- | -------------------------------- |
| `OLLAMA_MODEL`       | `llama3.2:3b`        | Ollama chat model                |
| `OLLAMA_BASE_URL`    | `http://localhost:11434` | Ollama server URL            |
| `EMBED_MODEL`        | `sentence-transformers/all-MiniLM-L6-v2` | HF embedding model |
| `STORE_DIR`          | `./store`            | Where the FAISS index is saved   |
| `CHUNK_SIZE`         | `1000`               | Characters per chunk             |
| `CHUNK_OVERLAP`      | `150`                | Overlap between chunks           |
| `TOP_K`              | `5`                  | Chunks retrieved per question    |

## Project layout

```
src/news_rag/
  config.py     # settings from env
  fetch.py      # URL -> clean LangChain Documents (trafilatura)
  index.py      # build/load FAISS, split + embed
  rag.py        # retrieval + Ollama answer chain with citations
  cli.py        # ingest / ask / stats / reset
```
