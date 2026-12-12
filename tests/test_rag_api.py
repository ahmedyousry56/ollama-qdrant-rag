"""End-to-end FastAPI integration tests using real in-memory Qdrant and mocked Ollama."""

from __future__ import annotations

import json
import math

import httpx
import pytest
from fastapi.testclient import TestClient
from qdrant_client import AsyncQdrantClient

from app.core.config import Settings
from app.core.container import ServiceContainer
from app.main import create_app
from app.services.chunking import ChunkingService
from app.services.embeddings import EmbeddingService
from app.services.ingestion import IngestionService
from app.services.llm import LlmService
from app.services.rag import NO_CONTEXT_ANSWER, RagService
from app.services.retrieval import RetrievalService
from app.services.vector_store import VectorStoreService


def _fake_topic_vector(text: str) -> list[float]:
    """Deterministic 4-dim semantic toy embedding for testing real Qdrant cosine search."""
    lower = text.lower()
    raw = [
        1.0 if any(w in lower for w in ("remote", "stipend", "office", "hybrid")) else 0.05,
        1.0 if any(w in lower for w in ("sev-1", "incident", "outage", "postmortem")) else 0.05,
        1.0 if any(w in lower for w in ("qdrant", "vector", "cosine", "nomic")) else 0.05,
        0.1,
    ]
    norm = math.sqrt(sum(v * v for v in raw))
    return [v / norm for v in raw]


def _make_mock_ollama_client() -> httpx.AsyncClient:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(
                200,
                json={
                    "models": [
                        {"name": "gemma4:latest"},
                        {"name": "hf.co/nomic-ai/nomic-embed-text-v1.5-GGUF:Q8_0"},
                    ]
                },
            )
        if request.url.path == "/api/embed":
            body = json.loads(request.content)
            vectors = [_fake_topic_vector(item) for item in body["input"]]
            return httpx.Response(200, json={"embeddings": vectors})
        if request.url.path == "/api/chat":
            body = json.loads(request.content)
            user_prompt = body["messages"][-1]["content"]
            return httpx.Response(
                200,
                json={
                    "model": body["model"],
                    "message": {
                        "role": "assistant",
                        "content": f"Grounded answer based on retrieved context [Source 1]. Prompt len={len(user_prompt)}",
                    },
                    "prompt_eval_count": 42,
                    "eval_count": 15,
                },
            )
        return httpx.Response(404)

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


@pytest.fixture
def test_client():
    settings = Settings(
        _env_file=None,
        app_name="Test RAG",
        app_host="127.0.0.1",
        app_port=8000,
        ollama_base_url="http://mock-ollama",
        ollama_llm_model="gemma4:latest",
        ollama_embed_model="hf.co/nomic-ai/nomic-embed-text-v1.5-GGUF:Q8_0",
        ollama_timeout_seconds=30.0,
        ollama_temperature=0.2,
        qdrant_url="http://mock-qdrant:6333",
        qdrant_api_key=None,
        qdrant_collection_name="test_rag",
        embedding_vector_size=4,
        embedding_batch_size=32,
        chunk_size=180,
        chunk_overlap=30,
        default_top_k=3,
        default_score_threshold=0.5,
    )
    mock_http = _make_mock_ollama_client()
    qdrant_mem = AsyncQdrantClient(location=":memory:")

    chunking = ChunkingService(
        default_chunk_size=settings.chunk_size,
        default_chunk_overlap=settings.chunk_overlap,
    )
    embeddings = EmbeddingService(
        base_url=settings.ollama_base_url,
        model=settings.ollama_embed_model,
        vector_size=settings.embedding_vector_size,
        timeout_seconds=settings.ollama_timeout_seconds,
        batch_size=settings.embedding_batch_size,
        http_client=mock_http,
    )
    vector_store = VectorStoreService(
        collection_name=settings.qdrant_collection_name,
        vector_size=settings.embedding_vector_size,
        client=qdrant_mem,
    )
    llm = LlmService(
        base_url=settings.ollama_base_url,
        model=settings.ollama_llm_model,
        temperature=settings.ollama_temperature,
        timeout_seconds=settings.ollama_timeout_seconds,
        http_client=mock_http,
    )
    ingestion = IngestionService(chunking, embeddings, vector_store)
    retrieval = RetrievalService(
        embeddings,
        vector_store,
        default_top_k=settings.default_top_k,
        default_score_threshold=settings.default_score_threshold,
    )
    rag = RagService(retrieval, llm)

    container = ServiceContainer(
        settings=settings,
        chunking=chunking,
        embeddings=embeddings,
        vector_store=vector_store,
        llm=llm,
        ingestion=ingestion,
        retrieval=retrieval,
        rag=rag,
    )

    app = create_app(settings=settings, container=container)
    with TestClient(app) as client:
        yield client


def test_full_rag_lifecycle(test_client: TestClient):
    # 1. Health check
    health = test_client.get("/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok"
    assert body["qdrant_connected"] is True
    assert body["ollama_connected"] is True

    # 2. Ingest two distinct documents (one text, one uploaded markdown file)
    r1 = test_client.post(
        "/rag/ingest",
        json={
            "document_id": "doc-hr",
            "source": "hr_policy.txt",
            "text": "Employees receive a $1,200 home office stipend and can work remote 3 days per week.",
            "metadata": {"department": "hr"},
        },
    )
    assert r1.status_code == 201
    assert r1.json()["chunks_created"] == 1

    r2 = test_client.post(
        "/rag/ingest/file",
        files={
            "file": (
                "oncall.md",
                b"SEV-1 incidents require acknowledgment within 15 minutes and a postmortem within 48 hours.",
                "text/markdown",
            )
        },
        data={"document_id": "doc-ops", "metadata_json": '{"department": "ops"}'},
    )
    assert r2.status_code == 201
    assert r2.json()["source"] == "oncall.md"

    # 3. Collection stats should show 2 vectors stored
    stats = test_client.get("/rag/collection")
    assert stats.status_code == 200
    assert stats.json()["points_count"] == 2

    # 4. Semantic search ranks HR doc #1 for a remote/stipend question
    search_resp = test_client.post(
        "/rag/search",
        json={"query": "What is the remote home office stipend?", "top_k": 2},
    )
    assert search_resp.status_code == 200
    results = search_resp.json()["results"]
    assert len(results) >= 1
    assert results[0]["document_id"] == "doc-hr"

    # 5. Metadata filter isolates ops document
    filtered = test_client.post(
        "/rag/search",
        json={
            "query": "SEV-1 incident outage",
            "metadata_filter": {"department": "ops"},
        },
    )
    assert filtered.status_code == 200
    assert len(filtered.json()["results"]) == 1
    assert filtered.json()["results"][0]["document_id"] == "doc-ops"

    # 6. Full RAG Q&A returns grounded answer + cited sources
    ask_resp = test_client.post(
        "/rag/ask",
        json={"question": "How fast must we respond to a SEV-1 outage?"},
    )
    assert ask_resp.status_code == 200
    ask_data = ask_resp.json()
    assert "[Source 1]" in ask_data["answer"]
    assert ask_data["sources"][0]["document_id"] == "doc-ops"

    # 7. Delete a document and verify point count drops to 1
    del_resp = test_client.delete("/rag/documents/doc-hr")
    assert del_resp.status_code == 200
    assert test_client.get("/rag/collection").json()["points_count"] == 1

    # 8. Reset collection and verify no-context graceful fallback
    reset_resp = test_client.delete("/rag/collection")
    assert reset_resp.status_code == 200
    assert test_client.get("/rag/collection").json()["points_count"] == 0

    empty_ask = test_client.post("/rag/ask", json={"question": "Any policies?"})
    assert empty_ask.status_code == 200
    assert empty_ask.json()["answer"] == NO_CONTEXT_ANSWER
    assert empty_ask.json()["sources"] == []
