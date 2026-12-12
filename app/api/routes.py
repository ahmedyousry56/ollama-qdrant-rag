"""REST API endpoints for Ingestion, Semantic Search, and RAG Generation."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Annotated, Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile, status
from fastapi.responses import StreamingResponse

from app.core.container import ServiceContainer
from app.schemas.rag import (
    AskRequest,
    AskResponse,
    CollectionStatsResponse,
    HealthResponse,
    IngestResponse,
    IngestTextRequest,
    SearchRequest,
    SearchResponse,
    SourceChunkSchema,
)

router = APIRouter()


def get_container(request: Request) -> ServiceContainer:
    """Retrieve the initialized ServiceContainer from FastAPI app state."""
    return request.app.state.container


ContainerDep = Annotated[ServiceContainer, Depends(get_container)]


@router.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check(container: ContainerDep) -> HealthResponse:
    """Check connectivity to Qdrant and Ollama, plus collection statistics."""
    qdrant_ok = await container.vector_store.health_check()
    ollama_ok = await container.llm.health_check()
    models = await container.llm.list_models() if ollama_ok else []

    if qdrant_ok:
        stats = await container.vector_store.get_collection_stats()
    else:
        stats = {
            "collection_name": container.settings.qdrant_collection_name,
            "exists": False,
            "points_count": 0,
            "vector_size": container.settings.embedding_vector_size,
            "distance": "Cosine",
        }

    overall = "ok" if (qdrant_ok and ollama_ok) else "degraded"
    return HealthResponse(
        status=overall,
        qdrant_connected=qdrant_ok,
        ollama_connected=ollama_ok,
        configured_llm_model=container.settings.ollama_llm_model,
        configured_embed_model=container.settings.ollama_embed_model,
        installed_ollama_models=models,
        collection=CollectionStatsResponse(**stats),
    )


@router.post(
    "/rag/ingest",
    response_model=IngestResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Ingestion"],
)
async def ingest_text(
    payload: IngestTextRequest,
    container: ContainerDep,
) -> IngestResponse:
    """Chunk raw text, embed chunks using nomic-embed-text-v1.5, and store in Qdrant."""
    try:
        result = await container.ingestion.ingest_text(
            text=payload.text,
            source=payload.source,
            document_id=payload.document_id,
            metadata=payload.metadata,
            chunk_size=payload.chunk_size,
            chunk_overlap=payload.chunk_overlap,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    return IngestResponse(
        document_id=result.document_id,
        source=result.source,
        chunks_created=result.chunks_created,
        collection_name=result.collection_name,
        point_ids=result.point_ids,
    )


@router.post(
    "/rag/ingest/file",
    response_model=IngestResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Ingestion"],
)
async def ingest_file(
    file: Annotated[UploadFile, File(description="Upload a .txt, .md, or .pdf document.")],
    container: ContainerDep,
    document_id: Annotated[str | None, Form()] = None,
    metadata_json: Annotated[
        str | None,
        Form(description='Optional JSON object of metadata (e.g. \'{"category": "hr"}\').'),
    ] = None,
    chunk_size: Annotated[int | None, Form()] = None,
    chunk_overlap: Annotated[int | None, Form()] = None,
) -> IngestResponse:
    """Extract text from an uploaded .txt, .md, or .pdf file and ingest it into Qdrant."""
    filename = file.filename or "uploaded.txt"
    content = await file.read()
    if not content:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded file is empty."
        )

    metadata: dict[str, Any] = {}
    if metadata_json:
        try:
            parsed = json.loads(metadata_json)
            if not isinstance(parsed, dict):
                raise TypeError("metadata_json must be a JSON object")
            metadata = parsed
        except (ValueError, TypeError) as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid metadata_json: {exc}",
            ) from exc

    try:
        result = await container.ingestion.ingest_file(
            filename=filename,
            content=content,
            document_id=document_id,
            metadata=metadata,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    return IngestResponse(
        document_id=result.document_id,
        source=result.source,
        chunks_created=result.chunks_created,
        collection_name=result.collection_name,
        point_ids=result.point_ids,
    )


@router.post("/rag/search", response_model=SearchResponse, tags=["Retrieval"])
async def semantic_search(
    payload: SearchRequest,
    container: ContainerDep,
) -> SearchResponse:
    """Run pure Top-K semantic search in Qdrant and inspect cosine similarity scores."""
    chunks = await container.retrieval.retrieve(
        query=payload.query,
        top_k=payload.top_k,
        score_threshold=payload.score_threshold,
        source=payload.source,
        document_id=payload.document_id,
        metadata_filter=payload.metadata_filter,
    )
    return SearchResponse(
        query=payload.query,
        results_count=len(chunks),
        results=[SourceChunkSchema.from_retrieved(c) for c in chunks],
    )


@router.post("/rag/ask", response_model=AskResponse, tags=["RAG"])
async def ask_rag(
    payload: AskRequest,
    container: ContainerDep,
) -> AskResponse:
    """Full RAG pipeline: retrieve Top-K chunks from Qdrant and generate a grounded Ollama answer."""
    result = await container.rag.ask(
        question=payload.question,
        top_k=payload.top_k,
        score_threshold=payload.score_threshold,
        source=payload.source,
        document_id=payload.document_id,
        metadata_filter=payload.metadata_filter,
        model=payload.model,
        temperature=payload.temperature,
    )
    return AskResponse(
        question=result.question,
        answer=result.answer,
        model=result.model,
        sources=[SourceChunkSchema.from_retrieved(c) for c in result.sources],
        prompt_eval_count=result.prompt_eval_count,
        eval_count=result.eval_count,
    )


@router.post("/rag/ask/stream", tags=["RAG"])
async def ask_rag_stream(
    payload: AskRequest,
    container: ContainerDep,
) -> StreamingResponse:
    """Streaming SSE RAG endpoint: emits retrieved sources first, then Ollama tokens."""
    chunks, token_stream = await container.rag.ask_stream(
        question=payload.question,
        top_k=payload.top_k,
        score_threshold=payload.score_threshold,
        source=payload.source,
        document_id=payload.document_id,
        metadata_filter=payload.metadata_filter,
        model=payload.model,
        temperature=payload.temperature,
    )

    async def event_generator() -> AsyncIterator[str]:
        sources_payload = [SourceChunkSchema.from_retrieved(c).model_dump() for c in chunks]
        yield f"event: sources\ndata: {json.dumps(sources_payload)}\n\n"
        async for token in token_stream:
            yield f"event: token\ndata: {json.dumps({'token': token})}\n\n"
        yield "event: done\ndata: {}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@router.get("/rag/collection", response_model=CollectionStatsResponse, tags=["Vector DB"])
async def collection_stats(container: ContainerDep) -> CollectionStatsResponse:
    """Inspect Qdrant collection info and point count."""
    stats = await container.vector_store.get_collection_stats()
    return CollectionStatsResponse(**stats)


@router.delete("/rag/documents/{document_id}", tags=["Vector DB"])
async def delete_document(
    document_id: str,
    container: ContainerDep,
) -> dict[str, str]:
    """Delete all stored chunks belonging to a specific document_id."""
    await container.vector_store.delete_document(document_id)
    return {"status": "deleted", "document_id": document_id}


@router.delete("/rag/collection", tags=["Vector DB"])
async def reset_collection(container: ContainerDep) -> dict[str, str]:
    """Clear and recreate the Qdrant vector collection."""
    await container.vector_store.reset_collection()
    return {
        "status": "reset",
        "collection_name": container.settings.qdrant_collection_name,
    }
