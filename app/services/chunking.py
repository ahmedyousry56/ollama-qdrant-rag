"""From-scratch document text extraction and overlapping chunking service."""

from __future__ import annotations

import io
import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader


@dataclass(frozen=True, slots=True)
class TextChunk:
    """A single chunk sliced from a source document."""

    text: str
    chunk_index: int
    start_char: int
    end_char: int

    @property
    def char_count(self) -> int:
        return len(self.text)


class ChunkingService:
    """Splits text into overlapping chunks while respecting natural boundaries.

    Rather than slicing blindly mid-word, this chunker prefers breaking at:
    1. Paragraph breaks (\\n\\n)
    2. Line breaks (\\n)
    3. Sentence endings (. ! ?)
    4. Word spaces
    5. Hard character boundary (fallback for very long unspaced tokens)
    """

    def __init__(self, default_chunk_size: int, default_chunk_overlap: int) -> None:
        if default_chunk_size <= 0:
            raise ValueError("default_chunk_size must be positive")
        if default_chunk_overlap < 0 or default_chunk_overlap >= default_chunk_size:
            raise ValueError("default_chunk_overlap must be >= 0 and < default_chunk_size")
        self.default_chunk_size = default_chunk_size
        self.default_chunk_overlap = default_chunk_overlap

    @staticmethod
    def clean_text(text: str) -> str:
        """Normalize line endings and collapse excessive blank lines/spaces."""
        normalized = text.replace("\r\n", "\n").replace("\r", "\n")
        # Collapse runs of spaces/tabs on a line while preserving newlines
        normalized = re.sub(r"[ \t]+", " ", normalized)
        # Collapse 3+ consecutive newlines down to a double newline (paragraph break)
        normalized = re.sub(r"\n{3,}", "\n\n", normalized)
        return normalized.strip()

    @staticmethod
    def extract_text_from_bytes(filename: str, content: bytes) -> str:
        """Extract plain text from .txt, .md, or .pdf files."""
        suffix = Path(filename).suffix.lower()

        if suffix in {".txt", ".md", ".markdown", ".csv", ".json"}:
            try:
                return content.decode("utf-8")
            except UnicodeDecodeError:
                return content.decode("latin-1")

        if suffix == ".pdf":
            reader = PdfReader(io.BytesIO(content))
            pages = [page.extract_text() or "" for page in reader.pages]
            return "\n\n".join(page.strip() for page in pages if page.strip())

        raise ValueError(
            f"Unsupported file type '{suffix or 'unknown'}'. Supported formats: .txt, .md, .pdf"
        )

    def chunk_text(
        self,
        text: str,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> list[TextChunk]:
        """Split text into overlapping TextChunk objects."""
        size = chunk_size if chunk_size is not None else self.default_chunk_size
        overlap = chunk_overlap if chunk_overlap is not None else self.default_chunk_overlap

        if size <= 0:
            raise ValueError("chunk_size must be positive")
        if overlap < 0 or overlap >= size:
            raise ValueError("chunk_overlap must be >= 0 and strictly less than chunk_size")

        cleaned = self.clean_text(text)
        if not cleaned:
            return []

        chunks: list[TextChunk] = []
        text_length = len(cleaned)
        start = 0
        chunk_index = 0

        while start < text_length:
            # Determine candidate end index
            target_end = min(start + size, text_length)
            if target_end < text_length:
                end = self._find_split_point(cleaned, start, target_end)
            else:
                end = text_length

            raw_slice = cleaned[start:end]
            stripped = raw_slice.strip()

            if stripped:
                leading_ws = len(raw_slice) - len(raw_slice.lstrip())
                actual_start = start + leading_ws
                actual_end = actual_start + len(stripped)
                chunks.append(
                    TextChunk(
                        text=stripped,
                        chunk_index=chunk_index,
                        start_char=actual_start,
                        end_char=actual_end,
                    )
                )
                chunk_index += 1

            if end >= text_length:
                break

            # Advance with overlap, snapping forward to avoid starting mid-word
            next_start = max(end - overlap, start + 1)
            next_start = self._snap_to_word_start(cleaned, next_start, end)
            start = next_start

        return chunks

    @staticmethod
    def _find_split_point(text: str, start: int, target_end: int) -> int:
        """Find the best natural boundary near target_end without making tiny chunks."""
        window = text[start:target_end]
        # Avoid splitting too early (keep at least 50% of chunk_size when possible)
        min_offset = len(window) // 2

        # 1. Paragraph break
        pos = window.rfind("\n\n")
        if pos >= min_offset:
            return start + pos + 2

        # 2. Single newline
        pos = window.rfind("\n")
        if pos >= min_offset:
            return start + pos + 1

        # 3. Sentence boundary (. ! ?) followed by whitespace
        for match in reversed(list(re.finditer(r"[.!?]\s+", window))):
            if match.end() >= min_offset:
                return start + match.end()

        # 4. Word boundary (space)
        pos = window.rfind(" ")
        if pos >= min_offset:
            return start + pos + 1

        # 5. Fallback: exact character limit
        return target_end

    @staticmethod
    def _snap_to_word_start(text: str, candidate: int, limit: int) -> int:
        """If candidate lands in the middle of a word, advance to the start of the next word."""
        if candidate <= 0 or candidate >= limit:
            return candidate
        if not text[candidate - 1].isspace() and not text[candidate].isspace():
            next_space = text.find(" ", candidate, limit)
            if next_space != -1 and next_space + 1 < limit:
                return next_space + 1
        return candidate
