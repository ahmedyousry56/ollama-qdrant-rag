"""Dependency injection container assembling all RAG services."""

from __future__ import annotations

from dataclasses import dataclass

from app.core.config import Settings
from app.services.chunking import ChunkingService
from app.services.embeddings import EmbeddingService
from app.services.ingestion import IngestionService
from app.services.llm import LlmService
from app.services.rag import RagService
from app.services.retrieval import RetrievalService
from app.services.vector_store import VectorStoreService


@dataclass
class ServiceContainer:
    """Holds initialized service singletons for the FastAPI app or CLI."""

    settings: Settings
    chunking: ChunkingService
    embeddings: EmbeddingService
    vector_store: VectorStoreService
    llm: LlmService
    ingestion: IngestionService
    retrieval: RetrievalService
    rag: RagService

    @classmethod
    def from_settings(cls, settings: Settings) -> ServiceContainer:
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
        )
        vector_store = VectorStoreService(
            collection_name=settings.qdrant_collection_name,
            vector_size=settings.embedding_vector_size,
            url=settings.qdrant_url,
            api_key=settings.qdrant_api_key,
        )
        llm = LlmService(
            base_url=settings.ollama_base_url,
            model=settings.ollama_llm_model,
            temperature=settings.ollama_temperature,
            timeout_seconds=settings.ollama_timeout_seconds,
        )
        ingestion = IngestionService(
            chunking_service=chunking,
            embedding_service=embeddings,
            vector_store=vector_store,
        )
        retrieval = RetrievalService(
            embedding_service=embeddings,
            vector_store=vector_store,
            default_top_k=settings.default_top_k,
            default_score_threshold=settings.default_score_threshold,
        )
        rag = RagService(
            retrieval_service=retrieval,
            llm_service=llm,
        )
        return cls(
            settings=settings,
            chunking=chunking,
            embeddings=embeddings,
            vector_store=vector_store,
            llm=llm,
            ingestion=ingestion,
            retrieval=retrieval,
            rag=rag,
        )

    async def close(self) -> None:
        await self.vector_store.close()
