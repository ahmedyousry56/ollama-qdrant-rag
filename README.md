# ollama-qdrant-rag

> 100% local, framework-free Retrieval-Augmented Generation (RAG) engine built from scratch in Python with **FastAPI**, **Qdrant**, **Ollama**, and **`nomic-embed-text-v1.5-GGUF`**.

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![Qdrant](https://img.shields.io/badge/Qdrant-Vector%20DB-dc244c.svg)](https://qdrant.tech/)
[![Ollama](https://img.shields.io/badge/Ollama-Local%20LLM-000000.svg)](https://ollama.com/)
[![Ruff](https://img.shields.io/badge/code%20style-ruff-261230.svg)](https://docs.astral.sh/ruff/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A **100% local, privacy-first Retrieval-Augmented Generation (RAG)** service engineered **from scratch in Python** — without high-level orchestration frameworks like LangChain or LlamaIndex.

It pairs **FastAPI** with **Qdrant** for vector similarity search, **`nomic-embed-text-v1.5-GGUF`** for local embeddings, and **Ollama** for grounded answer generation with inline source citations and real-time Server-Sent Events (SSE) streaming.

---

## Key Features

- **Framework-Free RAG Core** — Every stage (document extraction, chunking, task-prefixed embedding, vector indexing, cosine retrieval, prompt augmentation, and generation) is cleanly implemented in modular async Python services.
- **Boundary-Aware Overlapping Chunker** — Splits `.txt`, `.md`, and `.pdf` documents along natural paragraph, line, sentence, and word boundaries with configurable overlap so context isn't severed mid-thought.
- **Nomic Embed v1.5 GGUF Support** — Automatically applies Nomic's asymmetric task prefixes (`search_document:` for ingestion, `search_query:` for retrieval), supports batched embedding requests, and handles Matryoshka dimension truncation with L2 re-normalization.
- **Qdrant Vector Search & Metadata Filtering** — Auto-provisions Cosine-distance collections with payload indexes (`document_id`, `source`) and supports Top-K retrieval, similarity score thresholds, and custom JSON metadata filters.
- **Grounded Generation & SSE Streaming** — Enforces context-only answers with `[Source N]` inline citations, graceful no-context fallback to prevent hallucinations, and both JSON (`/rag/ask`) and token-streaming SSE (`/rag/ask/stream`) endpoints.
- **Strict Environment Configuration** — All runtime settings are loaded strictly from `.env` via Pydantic Settings with startup validation and zero hardcoded service URLs or model names in application code.
- **CLI & Automated Test Suite** — Includes an interactive terminal CLI (`scripts/cli.py`) and an async `pytest` suite covering chunking, embeddings, configuration validation, and full API lifecycle tests against an in-memory Qdrant instance.

---

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion["Ingestion Pipeline"]
        A["Document (.txt / .md / .pdf / text)"] --> B["ChunkingService<br/>Boundary-aware overlap"]
        B --> C["EmbeddingService<br/>search_document: + nomic-embed-text-v1.5-GGUF"]
        C --> D[("Qdrant Vector DB<br/>Cosine Similarity + Payloads")]
    end

    subgraph Query["Retrieval & Generation Pipeline"]
        Q["User Question"] --> QE["EmbeddingService<br/>search_query: + nomic-embed-text-v1.5-GGUF"]
        QE --> D
        D --> R["RetrievalService<br/>Top-K + Score Threshold + Metadata Filter"]
        R --> P["Prompt Augmentation<br/>[Source N] Grounded Context"]
        P --> L["LlmService<br/>Ollama /api/chat (JSON or SSE Stream)"]
        L --> ANS["Grounded Answer + Citations"]
    end
```

---

## Project Structure

```text
.
├── app/
│   ├── main.py                  # FastAPI app factory, lifespan, CORS, error handlers
│   ├── api/
│   │   └── routes.py            # REST & SSE streaming endpoints
│   ├── core/
│   │   ├── config.py            # Strict .env settings (pydantic-settings)
│   │   └── container.py         # Dependency injection container
│   ├── schemas/
│   │   └── rag.py               # Pydantic v2 request/response DTOs
│   └── services/
│       ├── chunking.py          # Overlapping text splitter & PDF/MD/TXT extractor
│       ├── embeddings.py        # Ollama /api/embed client (Nomic v1.5 + Matryoshka)
│       ├── vector_store.py      # Async Qdrant client (Cosine search, filters, CRUD)
│       ├── llm.py               # Async Ollama /api/chat client (sync & streaming)
│       ├── ingestion.py         # Ingestion pipeline orchestrator
│       ├── retrieval.py         # Retrieval pipeline & context formatter
│       └── rag.py               # End-to-end RAG orchestrator
├── data/
│   └── sample_knowledge_base.md # Sample document for quick testing
├── postman/
│   └── ollama-qdrant-rag.postman_collection.json # Importable Postman collection (all endpoints)
├── scripts/
│   └── cli.py                   # Terminal CLI (ingest, search, ask, chat, stats, reset)
├── tests/
│   ├── test_chunking.py         # Chunker & file extraction tests
│   ├── test_config.py           # Strict .env configuration tests
│   ├── test_embeddings.py       # Nomic prefix, batching & Matryoshka tests
│   └── test_rag_api.py          # End-to-end FastAPI + in-memory Qdrant tests
├── .github/workflows/ci.yml     # GitHub Actions CI (Ruff + Pytest)
├── docker-compose.yml           # Local Qdrant server + Web Dashboard
├── Makefile                     # Common dev, Docker, lint & test commands
├── .env.example                 # Environment configuration template
└── pyproject.toml               # Dependencies, Ruff & Pytest configuration
```

---

## Quick Start

### Prerequisites
- Python 3.11+
- [Docker](https://www.docker.com/) (for Qdrant)
- [Ollama](https://ollama.com/) running locally

### 1. Clone & Configure Environment
```bash
git clone https://github.com/ahmedyousry56/ollama-qdrant-rag.git
cd ollama-qdrant-rag
cp .env.example .env
```
Review `.env` and adjust `OLLAMA_LLM_MODEL` or `OLLAMA_EMBED_MODEL` to match your local Ollama models.

### 2. Start Qdrant
```bash
docker compose up -d
```
Qdrant Web Dashboard is available at http://localhost:6333/dashboard.

### 3. Pull Local Models in Ollama
```bash
# Pull Nomic Embed v1.5 (GGUF) for embeddings
ollama pull hf.co/nomic-ai/nomic-embed-text-v1.5-GGUF:Q8_0

# Pull a local chat LLM (or use any model installed in `ollama list`)
ollama pull gemma4:latest
```

### 4. Install Dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 5. Run the API Server
```bash
uvicorn app.main:app --reload
```
Interactive OpenAPI / Swagger docs are available at http://localhost:8000/docs.

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Verify Qdrant & Ollama connectivity, installed models, and collection stats |
| `POST` | `/rag/ingest` | Chunk raw text, generate embeddings, and upsert into Qdrant |
| `POST` | `/rag/ingest/file` | Upload and ingest a `.txt`, `.md`, or `.pdf` file with optional JSON metadata |
| `POST` | `/rag/search` | Pure Top-K semantic search returning chunks and cosine similarity scores |
| `POST` | `/rag/ask` | Full RAG pipeline returning a grounded answer, token counts, and cited sources |
| `POST` | `/rag/ask/stream` | Streaming SSE endpoint emitting `sources`, incremental `token`, and `done` events |
| `GET` | `/rag/collection` | Inspect Qdrant collection status, vector size, and stored point count |
| `DELETE` | `/rag/documents/{document_id}` | Delete all vectors belonging to a specific document |
| `DELETE` | `/rag/collection` | Reset and recreate the Qdrant collection |

### Example Requests

```bash
# Health check
curl http://localhost:8000/health

# Ingest a Markdown or PDF file
curl -X POST http://localhost:8000/rag/ingest/file \
  -F "file=@data/sample_knowledge_base.md" \
  -F 'metadata_json={"department": "engineering"}'

# Semantic search (inspect similarity scores)
curl -X POST http://localhost:8000/rag/search \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the home office stipend?", "top_k": 3}'

# Full RAG question answering
curl -X POST http://localhost:8000/rag/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the SEV-1 incident response rules?"}'
```

### Postman Collection

Import [`postman/ollama-qdrant-rag.postman_collection.json`](postman/ollama-qdrant-rag.postman_collection.json) into Postman to test every endpoint (`health`, raw text & file ingestion, semantic search, metadata filtering, RAG Q&A, SSE streaming, and collection management) with ready-to-use example payloads.

### CLI Usage

```bash
# Ingest a single file or an entire folder
python -m scripts.cli ingest data/sample_knowledge_base.md

# Semantic search
python -m scripts.cli search "How does chunk overlap work?"

# Ask a question (streamed output + cited sources)
python -m scripts.cli ask "What is the remote work policy?"

# Interactive chat loop
python -m scripts.cli chat

# Inspect or reset Qdrant collection
python -m scripts.cli stats
python -m scripts.cli reset
```

---

## Configuration Reference

All settings are read strictly from `.env`:

| Variable | Description | Example |
|---|---|---|
| `APP_NAME` | Application display name | `RAG From Scratch (Python)` |
| `APP_HOST` / `APP_PORT` | FastAPI bind host and port | `0.0.0.0` / `8000` |
| `OLLAMA_BASE_URL` | Base URL of the local Ollama server | `http://localhost:11434` |
| `OLLAMA_LLM_MODEL` | Ollama model for RAG generation | `gemma4:latest` |
| `OLLAMA_EMBED_MODEL` | Ollama GGUF embedding model | `hf.co/nomic-ai/nomic-embed-text-v1.5-GGUF:Q8_0` |
| `OLLAMA_TIMEOUT_SECONDS` | HTTP request timeout for Ollama calls | `120.0` |
| `OLLAMA_TEMPERATURE` | Sampling temperature (`0.0`–`2.0`) | `0.2` |
| `QDRANT_URL` | Qdrant REST endpoint | `http://localhost:6333` |
| `QDRANT_API_KEY` | Optional API key (leave empty for local Docker) | *(empty)* |
| `QDRANT_COLLECTION_NAME` | Target Qdrant collection name | `rag_documents` |
| `EMBEDDING_VECTOR_SIZE` | Vector dimensions (`768` default; supports Matryoshka) | `768` |
| `EMBEDDING_BATCH_SIZE` | Chunks per `/api/embed` batch request | `32` |
| `CHUNK_SIZE` | Target chunk size in characters | `500` |
| `CHUNK_OVERLAP` | Character overlap between consecutive chunks | `100` |
| `DEFAULT_TOP_K` | Default number of retrieved chunks | `5` |
| `DEFAULT_SCORE_THRESHOLD` | Minimum cosine similarity score (`0.0`–`1.0`) | `0.35` |

---

## Development & Testing

```bash
# Run unit & API integration tests
make test

# Check linting & formatting
make check

# Auto-format code with Ruff
make format
```

---

## License

This project is licensed under the [MIT License](LICENSE).
