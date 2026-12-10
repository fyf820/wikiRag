"""Baseline chunking: fixed-size chunks with overlap.

Matches the ragAgent baseline: 800 characters with 100-character overlap.
"""

from __future__ import annotations

from typing import List


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 100) -> List[str]:
    """Split text into overlapping chunks.

    Args:
        text: Raw text to chunk.
        chunk_size: Maximum characters per chunk.
        overlap: Number of characters to overlap between adjacent chunks.

    Returns:
        A list of text chunks. Empty list if input is empty.
    """
    if not text:
        return []
    chunks: List[str] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start = end - overlap
    return chunks
