"""Retrieval pipeline: User Query -> Query Embedding -> Qdrant Cosine Top-K Search."""

from __future__ import annotations

from typing import Any

from app.services.embeddings import EmbeddingService
from app.services.vector_store import RetrievedChunk, VectorStoreService


class RetrievalService:
    """Handles semantic search and context formatting for RAG augmentation."""

    def __init__(
        self,
        embedding_service: EmbeddingService,
        vector_store: VectorStoreService,
        default_top_k: int,
        default_score_threshold: float | None,
    ) -> None:
        self.embeddings = embedding_service
        self.vector_store = vector_store
        self.default_top_k = default_top_k
        self.default_score_threshold = default_score_threshold

    async def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        score_threshold: float | None = None,
        source: str | None = None,
        document_id: str | None = None,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        """Embed the query (with `search_query:` prefix) and search Qdrant."""
        k = top_k if top_k is not None else self.default_top_k
        threshold = score_threshold if score_threshold is not None else self.default_score_threshold

        # Step 1: Convert user query to vector using nomic-embed-text-v1.5
        query_vector = await self.embeddings.embed_query(query)

        # Step 2: Run Cosine similarity search in Qdrant
        return await self.vector_store.search(
            query_vector=query_vector,
            top_k=k,
            score_threshold=threshold,
            source=source,
            document_id=document_id,
            metadata_filter=metadata_filter,
        )

    @staticmethod
    def format_context(chunks: list[RetrievedChunk]) -> str:
        """Format retrieved chunks into clearly labeled context blocks for the LLM."""
        if not chunks:
            return ""

        blocks: list[str] = []
        for idx, chunk in enumerate(chunks, start=1):
            header = (
                f"[Source {idx} | file={chunk.source} | "
                f"chunk={chunk.chunk_index + 1}/{chunk.total_chunks} | "
                f"score={chunk.score:.3f}]"
            )
            blocks.append(f"{header}\n{chunk.text}")
        return "\n\n".join(blocks)
