"""Request and response schemas for the RAG REST API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from app.services.vector_store import RetrievedChunk


class IngestTextRequest(BaseModel):
    """Payload for POST /rag/ingest."""

    text: str = Field(
        ..., min_length=1, description="Raw document text to chunk, embed, and store."
    )
    source: str = Field(
        default="manual_input",
        min_length=1,
        description="Human-readable document name or origin (e.g. 'company_handbook.md').",
    )
    document_id: str | None = Field(
        default=None,
        description="Optional custom document ID (auto-generated UUID if omitted).",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Optional custom metadata attached to every chunk payload in Qdrant.",
    )
    chunk_size: int | None = Field(default=None, ge=50, le=8000)
    chunk_overlap: int | None = Field(default=None, ge=0, le=4000)


class IngestResponse(BaseModel):
    """Response returned after ingesting text or a file."""

    document_id: str
    source: str
    chunks_created: int
    collection_name: str
    point_ids: list[str]


class SourceChunkSchema(BaseModel):
    """A retrieved chunk with its cosine similarity score and payload metadata."""

    point_id: str
    score: float
    text: str
    document_id: str
    source: str
    chunk_index: int
    total_chunks: int
    metadata: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def from_retrieved(cls, chunk: RetrievedChunk) -> SourceChunkSchema:
        return cls(
            point_id=chunk.point_id,
            score=round(chunk.score, 4),
            text=chunk.text,
            document_id=chunk.document_id,
            source=chunk.source,
            chunk_index=chunk.chunk_index,
            total_chunks=chunk.total_chunks,
            metadata=chunk.metadata,
        )


class SearchRequest(BaseModel):
    """Payload for POST /rag/search (pure semantic search without LLM generation)."""

    query: str = Field(..., min_length=1, description="Natural-language search query.")
    top_k: int | None = Field(default=None, ge=1, le=50)
    score_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    source: str | None = Field(default=None, description="Optional exact match filter on source.")
    document_id: str | None = Field(
        default=None, description="Optional exact match filter on document_id."
    )
    metadata_filter: dict[str, Any] | None = Field(
        default=None,
        description="Optional exact match filters on custom payload metadata fields.",
    )


class SearchResponse(BaseModel):
    """Response returned by POST /rag/search."""

    query: str
    results_count: int
    results: list[SourceChunkSchema]


class AskRequest(BaseModel):
    """Payload for POST /rag/ask and POST /rag/ask/stream."""

    question: str = Field(..., min_length=1, description="Question to answer using RAG.")
    top_k: int | None = Field(default=None, ge=1, le=50)
    score_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    source: str | None = Field(default=None, description="Optional exact match filter on source.")
    document_id: str | None = Field(
        default=None, description="Optional exact match filter on document_id."
    )
    metadata_filter: dict[str, Any] | None = Field(default=None)
    model: str | None = Field(
        default=None,
        description="Optional Ollama LLM override (defaults to OLLAMA_LLM_MODEL in .env).",
    )
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)


class AskResponse(BaseModel):
    """Full RAG response with grounded answer, model info, and cited sources."""

    question: str
    answer: str
    model: str
    sources: list[SourceChunkSchema]
    prompt_eval_count: int | None = None
    eval_count: int | None = None


class CollectionStatsResponse(BaseModel):
    """Qdrant collection inspection payload."""

    collection_name: str
    exists: bool
    points_count: int
    vector_size: int
    distance: str
    status: str | None = None


class HealthResponse(BaseModel):
    """Health status of the API, Qdrant, and Ollama."""

    status: str
    qdrant_connected: bool
    ollama_connected: bool
    configured_llm_model: str
    configured_embed_model: str
    installed_ollama_models: list[str]
    collection: CollectionStatsResponse
