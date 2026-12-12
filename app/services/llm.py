"""Ollama LLM service for grounded RAG answer generation (sync and streaming)."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from dataclasses import dataclass

import httpx


class LlmServiceError(RuntimeError):
    """Raised when Ollama fails to generate a response."""


DEFAULT_SYSTEM_PROMPT = """You are a precise, helpful AI assistant answering questions using ONLY the retrieved context provided below.

Rules:
1. Ground every factual claim strictly in the provided context chunks.
2. Cite sources inline using their bracketed labels like [Source 1] or [Source 2].
3. If the context does not contain enough information to answer the question, explicitly say: "I couldn't find enough information in the provided documents to answer this question." Do NOT fabricate or guess facts.
4. Keep the answer clear, well-structured, and concise."""


@dataclass(frozen=True, slots=True)
class LlmResponse:
    """Structured response from Ollama /api/chat."""

    content: str
    model: str
    prompt_eval_count: int | None = None
    eval_count: int | None = None


class LlmService:
    """Interacts with a local Ollama server via /api/chat and /api/tags."""

    def __init__(
        self,
        base_url: str,
        model: str,
        temperature: float,
        timeout_seconds: float,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.timeout_seconds = timeout_seconds
        self._external_client = http_client

    @staticmethod
    def build_messages(
        question: str,
        context: str,
        system_prompt: str | None = None,
    ) -> list[dict[str, str]]:
        """Assemble the augmented prompt (system instructions + retrieved context + user query)."""
        return [
            {
                "role": "system",
                "content": system_prompt or DEFAULT_SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": (
                    f"Retrieved Context:\n"
                    f"------------------\n"
                    f"{context}\n"
                    f"------------------\n\n"
                    f"Question: {question}\n\n"
                    f"Answer using only the retrieved context above and cite sources:"
                ),
            },
        ]

    async def generate(
        self,
        question: str,
        context: str,
        model: str | None = None,
        temperature: float | None = None,
        system_prompt: str | None = None,
    ) -> LlmResponse:
        """Generate a grounded completion from Ollama."""
        chosen_model = model or self.model
        chosen_temp = self.temperature if temperature is None else temperature
        url = f"{self.base_url}/api/chat"
        payload = {
            "model": chosen_model,
            "messages": self.build_messages(question, context, system_prompt),
            "stream": False,
            "options": {"temperature": chosen_temp},
        }

        try:
            if self._external_client is not None:
                response = await self._external_client.post(url, json=payload)
            else:
                async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                    response = await client.post(url, json=payload)
            response.raise_for_status()
        except httpx.ConnectError as exc:
            raise LlmServiceError(
                f"Cannot connect to Ollama at {self.base_url}. Is Ollama running?"
            ) from exc
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text
            raise LlmServiceError(
                f"Ollama chat request failed ({exc.response.status_code}) for model "
                f"'{chosen_model}': {detail}. Make sure you pulled it with: "
                f"`ollama pull {chosen_model}`"
            ) from exc
        except httpx.HTTPError as exc:
            raise LlmServiceError(f"Ollama chat HTTP error: {exc}") from exc

        data = response.json()
        message = data.get("message") or {}
        content = str(message.get("content", "")).strip()
        return LlmResponse(
            content=content,
            model=str(data.get("model", chosen_model)),
            prompt_eval_count=data.get("prompt_eval_count"),
            eval_count=data.get("eval_count"),
        )

    async def stream_generate(
        self,
        question: str,
        context: str,
        model: str | None = None,
        temperature: float | None = None,
        system_prompt: str | None = None,
    ) -> AsyncIterator[str]:
        """Stream answer tokens incrementally from Ollama /api/chat."""
        chosen_model = model or self.model
        chosen_temp = self.temperature if temperature is None else temperature
        url = f"{self.base_url}/api/chat"
        payload = {
            "model": chosen_model,
            "messages": self.build_messages(question, context, system_prompt),
            "stream": True,
            "options": {"temperature": chosen_temp},
        }

        try:
            async with (
                httpx.AsyncClient(timeout=self.timeout_seconds) as client,
                client.stream("POST", url, json=payload) as response,
            ):
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line:
                        continue
                    chunk = json.loads(line)
                    token = (chunk.get("message") or {}).get("content", "")
                    if token:
                        yield token
                    if chunk.get("done"):
                        break
        except httpx.ConnectError as exc:
            raise LlmServiceError(
                f"Cannot connect to Ollama at {self.base_url}. Is Ollama running?"
            ) from exc
        except httpx.HTTPError as exc:
            raise LlmServiceError(f"Ollama streaming error: {exc}") from exc

    async def list_models(self) -> list[str]:
        """Return the list of locally installed Ollama model names."""
        url = f"{self.base_url}/api/tags"
        try:
            if self._external_client is not None:
                response = await self._external_client.get(url)
            else:
                async with httpx.AsyncClient(timeout=10.0) as client:
                    response = await client.get(url)
            response.raise_for_status()
            data = response.json()
            return [m["name"] for m in data.get("models", []) if "name" in m]
        except (httpx.HTTPError, ValueError):
            return []

    async def health_check(self) -> bool:
        """Return True if Ollama is reachable."""
        url = f"{self.base_url}/api/tags"
        try:
            if self._external_client is not None:
                response = await self._external_client.get(url)
            else:
                async with httpx.AsyncClient(timeout=5.0) as client:
                    response = await client.get(url)
            return response.status_code == 200
        except httpx.HTTPError:
            return False
