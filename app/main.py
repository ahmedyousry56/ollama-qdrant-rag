"""FastAPI application entrypoint for RAG From Scratch (Python)."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import router
from app.core.config import Settings, get_settings
from app.core.container import ServiceContainer
from app.services.embeddings import EmbeddingServiceError
from app.services.llm import LlmServiceError

logger = logging.getLogger(__name__)


def create_app(
    settings: Settings | None = None,
    container: ServiceContainer | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    app_settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        svc_container = container or ServiceContainer.from_settings(app_settings)
        app.state.container = svc_container
        try:
            await svc_container.vector_store.ensure_collection()
        except Exception as exc:
            logger.warning(
                "Could not initialize Qdrant collection on startup (%s). "
                "Start Qdrant with `docker compose up -d`.",
                exc,
            )
        yield
        if container is None:
            await svc_container.close()

    app = FastAPI(
        title=app_settings.app_name,
        description=(
            "Complete Retrieval-Augmented Generation (RAG) system built from scratch in Python "
            "using FastAPI, Qdrant, Ollama, and nomic-embed-text-v1.5-GGUF (no LangChain)."
        ),
        version="0.1.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(EmbeddingServiceError)
    async def handle_embedding_error(_request: Request, exc: EmbeddingServiceError) -> JSONResponse:
        return JSONResponse(status_code=502, content={"detail": str(exc)})

    @app.exception_handler(LlmServiceError)
    async def handle_llm_error(_request: Request, exc: LlmServiceError) -> JSONResponse:
        return JSONResponse(status_code=502, content={"detail": str(exc)})

    app.include_router(router)
    return app


app = create_app()
