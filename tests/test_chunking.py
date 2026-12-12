"""Unit tests for the from-scratch ChunkingService."""

from __future__ import annotations

import itertools

import pytest

from app.services.chunking import ChunkingService


def test_chunk_text_creates_overlapping_chunks():
    chunker = ChunkingService(default_chunk_size=120, default_chunk_overlap=30)
    text = (
        "Retrieval-Augmented Generation combines information retrieval with text generation. "
        "First, documents are split into smaller overlapping chunks so context is preserved. "
        "Next, each chunk is transformed into a vector embedding and stored inside Qdrant. "
        "Finally, user queries search for top matching chunks before calling the Ollama LLM."
    )

    chunks = chunker.chunk_text(text)

    assert len(chunks) >= 3
    assert all(chunk.char_count <= 120 for chunk in chunks)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))

    # Verify consecutive chunks share overlapping words
    for prev, curr in itertools.pairwise(chunks):
        prev_tail_words = set(prev.text.split()[-8:])
        curr_head_words = set(curr.text.split()[:8])
        assert prev_tail_words & curr_head_words, "Expected overlapping words between chunks"


def test_chunk_text_empty_and_whitespace():
    chunker = ChunkingService(default_chunk_size=500, default_chunk_overlap=100)
    assert chunker.chunk_text("   \n\n\t  ") == []


def test_chunk_text_invalid_parameters():
    chunker = ChunkingService(default_chunk_size=500, default_chunk_overlap=100)
    with pytest.raises(ValueError):
        chunker.chunk_text("hello", chunk_size=100, chunk_overlap=100)
    with pytest.raises(ValueError):
        chunker.chunk_text("hello", chunk_size=0, chunk_overlap=0)


def test_extract_text_from_bytes():
    chunker = ChunkingService(default_chunk_size=500, default_chunk_overlap=100)
    md_text = chunker.extract_text_from_bytes("notes.md", b"# Hello\nRAG from scratch.")
    assert "RAG from scratch." in md_text

    with pytest.raises(ValueError, match="Unsupported file type"):
        chunker.extract_text_from_bytes("archive.zip", b"PK\x03\x04")
