"""Complete RAG orchestrator: Retrieval -> Prompt Augmentation -> Ollama Generation."""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

from app.services.llm import LlmService
from app.services.retrieval import RetrievalService
from app.services.vector_store import RetrievedChunk

NO_CONTEXT_ANSWER = (
    "I couldn't find any relevant information in the knowledge base to answer your question."
)


@dataclass(frozen=True, slots=True)
class RagAnswer:
    """Complete RAG output containing the grounded answer and retrieved sources."""

    question: str
    answer: str
    model: str
    sources: list[RetrievedChunk]
    prompt_eval_count: int | None = None
    eval_count: int | None = None


class RagService:
    """Combines RetrievalService and LlmService into a complete RAG system."""

    def __init__(
        self,
        retrieval_service: RetrievalService,
        llm_service: LlmService,
    ) -> None:
        self.retrieval = retrieval_service
        self.llm = llm_service

    async def ask(
        self,
        question: str,
        top_k: int | None = None,
        score_threshold: float | None = None,
        source: str | None = None,
        document_id: str | None = None,
        metadata_filter: dict[str, Any] | None = None,
        model: str | None = None,
        temperature: float | None = None,
    ) -> RagAnswer:
        """Execute full Retrieval-Augmented Generation for a user question."""
        # 1. Retrieval: semantic search in Qdrant
        chunks = await self.retrieval.retrieve(
            query=question,
            top_k=top_k,
            score_threshold=score_threshold,
            source=source,
            document_id=document_id,
            metadata_filter=metadata_filter,
        )

        if not chunks:
            return RagAnswer(
                question=question,
                answer=NO_CONTEXT_ANSWER,
                model=model or self.llm.model,
                sources=[],
            )

        # 2. Augmentation: format retrieved chunks into a grounded context block
        context = self.retrieval.format_context(chunks)

        # 3. Generation: send augmented prompt to local Ollama LLM
        llm_response = await self.llm.generate(
            question=question,
            context=context,
            model=model,
            temperature=temperature,
        )

        return RagAnswer(
            question=question,
            answer=llm_response.content,
            model=llm_response.model,
            sources=chunks,
            prompt_eval_count=llm_response.prompt_eval_count,
            eval_count=llm_response.eval_count,
        )

    async def ask_stream(
        self,
        question: str,
        top_k: int | None = None,
        score_threshold: float | None = None,
        source: str | None = None,
        document_id: str | None = None,
        metadata_filter: dict[str, Any] | None = None,
        model: str | None = None,
        temperature: float | None = None,
    ) -> tuple[list[RetrievedChunk], AsyncIterator[str]]:
        """Retrieve sources first, then return an async stream of LLM answer tokens."""
        chunks = await self.retrieval.retrieve(
            query=question,
            top_k=top_k,
            score_threshold=score_threshold,
            source=source,
            document_id=document_id,
            metadata_filter=metadata_filter,
        )

        if not chunks:

            async def _empty_stream() -> AsyncIterator[str]:
                yield NO_CONTEXT_ANSWER

            return [], _empty_stream()

        context = self.retrieval.format_context(chunks)
        token_stream = self.llm.stream_generate(
            question=question,
            context=context,
            model=model,
            temperature=temperature,
        )
        return chunks, token_stream
