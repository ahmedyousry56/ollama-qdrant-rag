"""Ingestion pipeline: Document -> Chunking -> Embedding -> Qdrant Vector Storage."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any

from app.services.chunking import ChunkingService
from app.services.embeddings import EmbeddingService
from app.services.vector_store import VectorStoreService


@dataclass(frozen=True, slots=True)
class IngestionResult:
    """Summary returned after ingesting a document into Qdrant."""

    document_id: str
    source: str
    chunks_created: int
    point_ids: list[str]
    collection_name: str


class IngestionService:
    """Orchestrates the end-to-end RAG ingestion pipeline."""

    def __init__(
        self,
        chunking_service: ChunkingService,
        embedding_service: EmbeddingService,
        vector_store: VectorStoreService,
    ) -> None:
        self.chunking = chunking_service
        self.embeddings = embedding_service
        self.vector_store = vector_store

    async def ingest_text(
        self,
        text: str,
        source: str = "manual_input",
        document_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> IngestionResult:
        """Chunk raw text, embed chunks with Nomic v1.5, and store vectors in Qdrant."""
        doc_id = document_id or str(uuid.uuid4())

        # Step 1: Split text into overlapping chunks
        chunks = self.chunking.chunk_text(
            text=text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        if not chunks:
            raise ValueError("Input text produced zero non-empty chunks after cleaning.")

        chunk_texts = [chunk.text for chunk in chunks]

        # Step 2: Generate embeddings (prefixed with 'search_document: ')
        vectors = await self.embeddings.embed_documents(chunk_texts)

        # Step 3: Store vectors and payload metadata in Qdrant
        point_ids = await self.vector_store.upsert_chunks(
            document_id=doc_id,
            source=source,
            chunks=chunk_texts,
            vectors=vectors,
            metadata=metadata,
        )

        return IngestionResult(
            document_id=doc_id,
            source=source,
            chunks_created=len(chunks),
            point_ids=point_ids,
            collection_name=self.vector_store.collection_name,
        )

    async def ingest_file(
        self,
        filename: str,
        content: bytes,
        document_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> IngestionResult:
        """Extract text from an uploaded file (.txt, .md, .pdf) and run ingestion."""
        extracted_text = self.chunking.extract_text_from_bytes(filename=filename, content=content)
        file_metadata = {"filename": filename, **(metadata or {})}
        return await self.ingest_text(
            text=extracted_text,
            source=filename,
            document_id=document_id,
            metadata=file_metadata,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
