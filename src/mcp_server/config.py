"""Configuration constants for the MCP knowledge-base server."""

from __future__ import annotations

from pathlib import Path

DEFAULT_INDEX_PATH = Path("data/indexes/test-baseline")
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_OLLAMA_MODEL = "qwen2.5:7b"
INDEXES_DIR = Path("data/indexes")

CHUNK_SIZE = 800
CHUNK_OVERLAP = 100
SUMMARIZE_MAX_CONTEXT_CHARS = 4000
