"""Application configuration loaded strictly from environment variables / .env."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Centralized configuration sourced strictly from .env / environment variables."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Application
    app_name: str
    app_host: str
    app_port: int = Field(ge=1, le=65535)

    # Ollama (LLM + GGUF Embeddings)
    ollama_base_url: str
    ollama_llm_model: str
    ollama_embed_model: str
    ollama_timeout_seconds: float = Field(gt=0.0)
    ollama_temperature: float = Field(ge=0.0, le=2.0)

    # Qdrant Vector Database
    qdrant_url: str
    qdrant_api_key: str | None = None
    qdrant_collection_name: str
    embedding_vector_size: int = Field(ge=1, le=4096)
    embedding_batch_size: int = Field(ge=1, le=512)

    # Chunking
    chunk_size: int = Field(ge=50, le=8000)
    chunk_overlap: int = Field(ge=0, le=4000)

    # Retrieval
    default_top_k: int = Field(ge=1, le=50)
    default_score_threshold: float = Field(ge=0.0, le=1.0)

    @field_validator("qdrant_api_key", mode="before")
    @classmethod
    def _empty_str_to_none(cls, value: str | None) -> str | None:
        if isinstance(value, str) and not value.strip():
            return None
        return value


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance loaded from .env."""
    return Settings()  # type: ignore[call-arg]
