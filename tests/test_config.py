"""Tests verifying Settings loads strictly from .env without hardcoded fallbacks."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.core.config import Settings, get_settings


def test_settings_loads_from_dotenv():
    get_settings.cache_clear()
    settings = get_settings()
    assert settings.ollama_base_url
    assert settings.ollama_llm_model
    assert settings.ollama_embed_model
    assert settings.qdrant_url
    assert settings.qdrant_collection_name


def test_settings_fails_without_env_values():
    with pytest.raises(ValidationError):
        Settings(_env_file=None)  # type: ignore[call-arg]
