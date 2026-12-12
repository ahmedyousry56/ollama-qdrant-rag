"""Qdrant vector database service: collection management, upserts, and semantic search."""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from typing import Any

from qdrant_client import AsyncQdrantClient
from qdrant_client.http import models as qmodels

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    """A single chunk returned by Qdrant semantic similarity search."""

    point_id: str
    score: float
    text: str
    document_id: str
    source: str
    chunk_index: int
    total_chunks: int
    metadata: dict[str, Any]


class VectorStoreService:
    """Manages storing vectors + payloads and running cosine similarity search in Qdrant."""

    def __init__(
        self,
        collection_name: str,
        vector_size: int,
        url: str | None = None,
        api_key: str | None = None,
        client: AsyncQdrantClient | None = None,
    ) -> None:
        self.collection_name = collection_name
        self.vector_size = vector_size
        if client is not None:
            self.client = client
        else:
            if not url:
                raise ValueError("Either 'url' or 'client' must be provided to VectorStoreService.")
            self.client = AsyncQdrantClient(
                url=url,
                api_key=api_key or None,
            )

    async def ensure_collection(self) -> None:
        """Create the Qdrant collection with Cosine distance if it does not exist."""
        exists = await self.client.collection_exists(self.collection_name)
        if not exists:
            await self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=qmodels.VectorParams(
                    size=self.vector_size,
                    distance=qmodels.Distance.COSINE,
                ),
            )
            # Create payload indexes for fast metadata filtering (supported on Qdrant server)
            for field_name in ("document_id", "source"):
                try:
                    await self.client.create_payload_index(
                        collection_name=self.collection_name,
                        field_name=field_name,
                        field_schema=qmodels.PayloadSchemaType.KEYWORD,
                    )
                except Exception as exc:
                    logger.debug("Skipping payload index for %s: %s", field_name, exc)

    async def upsert_chunks(
        self,
        document_id: str,
        source: str,
        chunks: list[str],
        vectors: list[list[float]],
        metadata: dict[str, Any] | None = None,
    ) -> list[str]:
        """Store chunk embeddings and payload metadata as Qdrant points."""
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        if not chunks:
            return []

        await self.ensure_collection()

        total_chunks = len(chunks)
        extra_metadata = metadata or {}
        points: list[qmodels.PointStruct] = []
        point_ids: list[str] = []

        for idx, (chunk_text, vector) in enumerate(zip(chunks, vectors, strict=True)):
            point_id = str(uuid.uuid4())
            point_ids.append(point_id)
            payload: dict[str, Any] = {
                "text": chunk_text,
                "document_id": document_id,
                "source": source,
                "chunk_index": idx,
                "total_chunks": total_chunks,
                "metadata": extra_metadata,
            }
            points.append(
                qmodels.PointStruct(
                    id=point_id,
                    vector=vector,
                    payload=payload,
                )
            )

        await self.client.upsert(
            collection_name=self.collection_name,
            points=points,
            wait=True,
        )
        return point_ids

    async def search(
        self,
        query_vector: list[float],
        top_k: int = 5,
        score_threshold: float | None = None,
        source: str | None = None,
        document_id: str | None = None,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        """Run Top-K cosine similarity search with optional metadata filtering."""
        exists = await self.client.collection_exists(self.collection_name)
        if not exists:
            return []

        conditions: list[qmodels.FieldCondition] = []
        if source:
            conditions.append(
                qmodels.FieldCondition(key="source", match=qmodels.MatchValue(value=source))
            )
        if document_id:
            conditions.append(
                qmodels.FieldCondition(
                    key="document_id", match=qmodels.MatchValue(value=document_id)
                )
            )
        if metadata_filter:
            for key, value in metadata_filter.items():
                conditions.append(
                    qmodels.FieldCondition(
                        key=f"metadata.{key}",
                        match=qmodels.MatchValue(value=value),
                    )
                )

        query_filter = qmodels.Filter(must=conditions) if conditions else None

        response = await self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            query_filter=query_filter,
            limit=top_k,
            score_threshold=score_threshold,
            with_payload=True,
        )

        results: list[RetrievedChunk] = []
        for point in response.points:
            payload = point.payload or {}
            results.append(
                RetrievedChunk(
                    point_id=str(point.id),
                    score=float(point.score),
                    text=str(payload.get("text", "")),
                    document_id=str(payload.get("document_id", "")),
                    source=str(payload.get("source", "unknown")),
                    chunk_index=int(payload.get("chunk_index", 0)),
                    total_chunks=int(payload.get("total_chunks", 1)),
                    metadata=dict(payload.get("metadata") or {}),
                )
            )
        return results

    async def delete_document(self, document_id: str) -> None:
        """Delete all vectors belonging to a specific document_id."""
        exists = await self.client.collection_exists(self.collection_name)
        if not exists:
            return

        await self.client.delete(
            collection_name=self.collection_name,
            points_selector=qmodels.FilterSelector(
                filter=qmodels.Filter(
                    must=[
                        qmodels.FieldCondition(
                            key="document_id",
                            match=qmodels.MatchValue(value=document_id),
                        )
                    ]
                )
            ),
            wait=True,
        )

    async def reset_collection(self) -> None:
        """Drop and recreate the Qdrant collection."""
        if await self.client.collection_exists(self.collection_name):
            await self.client.delete_collection(self.collection_name)
        await self.ensure_collection()

    async def get_collection_stats(self) -> dict[str, Any]:
        """Return collection statistics for inspection/health endpoints."""
        exists = await self.client.collection_exists(self.collection_name)
        if not exists:
            return {
                "collection_name": self.collection_name,
                "exists": False,
                "points_count": 0,
                "vector_size": self.vector_size,
                "distance": "Cosine",
            }

        info = await self.client.get_collection(self.collection_name)
        return {
            "collection_name": self.collection_name,
            "exists": True,
            "points_count": info.points_count or 0,
            "status": str(info.status),
            "vector_size": self.vector_size,
            "distance": "Cosine",
        }

    async def health_check(self) -> bool:
        """Check whether Qdrant is reachable."""
        try:
            await self.client.get_collections()
            return True
        except Exception:
            return False

    async def close(self) -> None:
        """Close the underlying Qdrant client."""
        await self.client.close()
