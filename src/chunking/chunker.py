"""Deterministic paragraph-aware character chunking."""

from __future__ import annotations

import re
from typing import Any, Iterator


_WHITESPACE_BOUNDARY = re.compile(r"\s")
_SENTENCE_BOUNDARY = re.compile(r"[.!?](?:[\"'”’)]*)\s+")


def chunk_document(
    document: dict[str, Any],
    *,
    chunk_size: int = 800,
    overlap: int = 100,
) -> list[dict[str, Any]]:
    """Split one normalized document record into overlapping chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if overlap < 0:
        raise ValueError("overlap must be zero or greater")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    text = document.get("text")
    if not isinstance(text, str):
        raise ValueError("document text must be a string")

    document_id = str(document["id"])
    source = {
        "source_dataset": document.get("source_dataset", ""),
        "source_split": document.get("source_split", ""),
        "source_row": document.get("source_row"),
        "metadata": document.get("metadata", {}) or {},
    }

    if not text.strip():
        return []

    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    ranges = _chunk_ranges(text, chunk_size=chunk_size, overlap=overlap)

    chunks = []
    for chunk_index, (start, end) in enumerate(ranges):
        raw_chunk = text[start:end]
        trimmed_chunk = raw_chunk.strip()
        if not trimmed_chunk:
            continue

        trimmed_start = start + len(raw_chunk) - len(raw_chunk.lstrip())
        chunks.append({
            "id": f"{document_id}:chunk:{chunk_index}",
            "document_id": document_id,
            "chunk_index": chunk_index,
            "text": trimmed_chunk,
            "start_char": trimmed_start,
            "end_char": trimmed_start + len(trimmed_chunk),
            **source,
        })
    return chunks


def _chunk_ranges(text: str, *, chunk_size: int, overlap: int) -> list[tuple[int, int]]:
    ranges = []
    start = 0

    while start < len(text):
        remaining = len(text) - start
        if remaining <= chunk_size:
            end = len(text)
        else:
            end = _preferred_end(text, start, chunk_size)

        if end <= start:
            end = min(start + chunk_size, len(text))
        ranges.append((start, end))

        if end == len(text):
            break

        start = max(start + 1, end - overlap)

    return ranges


def _preferred_end(text: str, start: int, chunk_size: int) -> int:
    limit = min(start + chunk_size, len(text))
    minimum = start + max(1, int(chunk_size * 0.5))

    # Prefer a paragraph break in the latter half of the chunk.
    newline_candidates = [
        match.end() for match in re.finditer(r"\n\s*\n", text[start:limit], re.MULTILINE)
        if start + match.end() >= minimum
    ]
    if newline_candidates:
        return start + newline_candidates[-1]

    # Prefer the end of a sentence next.
    sentence_candidates = [
        match.end() for match in _SENTENCE_BOUNDARY.finditer(text[start:limit])
        if start + match.end() >= minimum
    ]
    if sentence_candidates:
        return start + sentence_candidates[-1]

    # Fall back to a whitespace boundary near the configured size.
    whitespace_candidates = [
        match.start() for match in _WHITESPACE_BOUNDARY.finditer(text[start:limit])
        if start + match.start() >= minimum
    ]
    if whitespace_candidates:
        return start + whitespace_candidates[-1]

    return limit


def iter_documents(path: str) -> Iterator[dict[str, Any]]:
    """Yield normalized JSONL document records."""
    import json

    with open(path, "r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON on line {line_number} of {path}: {error}") from error
