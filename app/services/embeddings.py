"""Ollama embedding service configured for nomic-embed-text-v1.5-GGUF.

Important Nomic Embed v1.5 details:
- Uses task prefixes:
    - "search_document: " when embedding documents/chunks to store in Qdrant
    - "search_query: " when embedding user queries for semantic search
- Native vector dimension is 768, with Matryoshka Representation Learning support
  (can truncate + L2-normalize to 512, 256, 128, or 64 dimensions if configured).
"""

from __future__ import annotations

import math
from typing import Literal

import httpx

TaskPrefix = Literal["search_document", "search_query"]


class EmbeddingServiceError(RuntimeError):
    """Raised when Ollama fails to generate embeddings."""


class EmbeddingService:
    """Generates vector embeddings via Ollama's /api/embed API."""

    def __init__(
        self,
        base_url: str,
        model: str,
        vector_size: int,
        timeout_seconds: float,
        batch_size: int,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.vector_size = vector_size
        self.timeout_seconds = timeout_seconds
        self.batch_size = batch_size
        self._external_client = http_client

    @staticmethod
    def apply_nomic_prefix(text: str, task: TaskPrefix) -> str:
        """Prepend the required Nomic v1.5 task prefix if not already present."""
        prefix = f"{task}: "
        stripped = text.strip()
        if stripped.startswith(
            ("search_document:", "search_query:", "clustering:", "classification:")
        ):
            return stripped
        return f"{prefix}{stripped}"

    @staticmethod
    def normalize_vector(vector: list[float]) -> list[float]:
        """L2-normalize a vector (used after Matryoshka dimension truncation)."""
        norm = math.sqrt(sum(x * x for x in vector))
        if norm == 0.0:
            return vector
        return [x / norm for x in vector]

    def _fit_dimensions(self, vector: list[float]) -> list[float]:
        """Ensure vector matches configured vector_size (supports Matryoshka truncation)."""
        if len(vector) == self.vector_size:
            return vector
        if len(vector) > self.vector_size:
            return self.normalize_vector(vector[: self.vector_size])
        raise EmbeddingServiceError(
            f"Embedding model '{self.model}' returned {len(vector)}-dim vector, "
            f"which is smaller than configured EMBEDDING_VECTOR_SIZE={self.vector_size}."
        )

    async def _embed_batch(self, prefixed_texts: list[str]) -> list[list[float]]:
        """Call Ollama /api/embed for a single batch of texts."""
        url = f"{self.base_url}/api/embed"
        payload = {"model": self.model, "input": prefixed_texts}

        try:
            if self._external_client is not None:
                response = await self._external_client.post(url, json=payload)
            else:
                async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                    response = await client.post(url, json=payload)
            response.raise_for_status()
        except httpx.ConnectError as exc:
            raise EmbeddingServiceError(
                f"Cannot connect to Ollama at {self.base_url}. Is Ollama running?"
            ) from exc
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text
            raise EmbeddingServiceError(
                f"Ollama embedding request failed ({exc.response.status_code}) for model "
                f"'{self.model}': {detail}. Make sure you pulled it with: "
                f"`ollama pull {self.model}`"
            ) from exc
        except httpx.HTTPError as exc:
            raise EmbeddingServiceError(f"Ollama embedding HTTP error: {exc}") from exc

        data = response.json()
        embeddings = data.get("embeddings")
        if not isinstance(embeddings, list) or len(embeddings) != len(prefixed_texts):
            raise EmbeddingServiceError(
                f"Unexpected response from Ollama /api/embed: expected {len(prefixed_texts)} "
                f"embeddings, got {len(embeddings) if isinstance(embeddings, list) else type(embeddings)}"
            )

        return [self._fit_dimensions(vec) for vec in embeddings]

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed document chunks with the Nomic `search_document:` prefix."""
        if not texts:
            return []

        prefixed = [self.apply_nomic_prefix(t, "search_document") for t in texts]
        all_vectors: list[list[float]] = []

        for idx in range(0, len(prefixed), self.batch_size):
            batch = prefixed[idx : idx + self.batch_size]
            batch_vectors = await self._embed_batch(batch)
            all_vectors.extend(batch_vectors)

        return all_vectors

    async def embed_query(self, query: str) -> list[float]:
        """Embed a user search query with the Nomic `search_query:` prefix."""
        if not query.strip():
            raise ValueError("Query must not be empty")
        prefixed = [self.apply_nomic_prefix(query, "search_query")]
        vectors = await self._embed_batch(prefixed)
        return vectors[0]
