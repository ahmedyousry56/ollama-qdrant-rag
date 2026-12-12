"""Unit tests for Nomic v1.5 EmbeddingService (prefixes, Matryoshka truncation, batching)."""

from __future__ import annotations

import json
import math

import httpx
import pytest

from app.services.embeddings import EmbeddingService, EmbeddingServiceError


def test_nomic_prefixes_applied_once():
    assert (
        EmbeddingService.apply_nomic_prefix("hello world", "search_document")
        == "search_document: hello world"
    )
    assert (
        EmbeddingService.apply_nomic_prefix("what is rag?", "search_query")
        == "search_query: what is rag?"
    )
    # Already prefixed text should not be double-prefixed
    assert (
        EmbeddingService.apply_nomic_prefix("search_query: what is rag?", "search_query")
        == "search_query: what is rag?"
    )


async def test_embed_documents_and_matryoshka_truncation():
    captured_inputs: list[list[str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/embed"
        body = json.loads(request.content)
        inputs = body["input"]
        captured_inputs.append(inputs)
        # Return 8-dim vectors so we can test Matryoshka truncation down to 4 dims
        embeddings = [[3.0, 4.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0] for _ in inputs]
        return httpx.Response(200, json={"embeddings": embeddings})

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        service = EmbeddingService(
            base_url="http://mock-ollama",
            model="hf.co/nomic-ai/nomic-embed-text-v1.5-GGUF:Q8_0",
            vector_size=4,
            timeout_seconds=30.0,
            batch_size=2,
            http_client=client,
        )
        vectors = await service.embed_documents(["doc one", "doc two", "doc three"])

    # 3 docs with batch_size=2 -> 2 batches
    assert len(captured_inputs) == 2
    assert captured_inputs[0] == ["search_document: doc one", "search_document: doc two"]
    assert captured_inputs[1] == ["search_document: doc three"]

    # Truncated to 4 dims and L2-normalized ([3, 4, 0, 0] -> [0.6, 0.8, 0, 0])
    assert len(vectors) == 3
    assert len(vectors[0]) == 4
    assert math.isclose(vectors[0][0], 0.6, rel_tol=1e-6)
    assert math.isclose(vectors[0][1], 0.8, rel_tol=1e-6)


async def test_embed_query_http_error_raises_friendly_error():
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, text='{"error":"model not found"}')

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        service = EmbeddingService(
            base_url="http://mock-ollama",
            model="missing-model",
            vector_size=4,
            timeout_seconds=30.0,
            batch_size=32,
            http_client=client,
        )
        with pytest.raises(EmbeddingServiceError, match="ollama pull missing-model"):
            await service.embed_query("test query")
