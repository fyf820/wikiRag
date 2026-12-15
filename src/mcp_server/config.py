"""Configuration constants for the MCP knowledge-base server."""

from __future__ import annotations

import os
from pathlib import Path

DEFAULT_INDEX_PATH = Path("data/indexes/test-baseline")
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_OLLAMA_MODEL = "qwen2.5:7b"
INDEXES_DIR = Path("data/indexes")

CHUNK_SIZE = 800
CHUNK_OVERLAP = 100
SUMMARIZE_MAX_CONTEXT_CHARS = 4000

# Safety defaults: write-capable tools are disabled unless explicitly enabled.
MCP_ENABLE_WRITE_TOOLS = os.getenv("MCP_ENABLE_WRITE_TOOLS", "0").lower() in {"1", "true", "yes"}

# ingest_url safety controls
INGEST_MAX_BYTES = int(os.getenv("MCP_INGEST_MAX_BYTES", str(1_000_000)))  # 1 MB default
INGEST_TIMEOUT_SECONDS = int(os.getenv("MCP_INGEST_TIMEOUT_SECONDS", "15"))
INGEST_MAX_REDIRECTS = int(os.getenv("MCP_INGEST_MAX_REDIRECTS", "3"))
INGEST_BLOCK_PRIVATE_NETWORKS = os.getenv("MCP_INGEST_BLOCK_PRIVATE_NETWORKS", "1").lower() in {
    "1",
    "true",
    "yes",
}


def ingest_allowlist() -> set[str]:
    """Return lowercase allowed hostnames/domains for ingest_url.

    MCP_INGEST_ALLOWLIST is a comma-separated list of hostnames or domains.
    An entry like "example.com" allows example.com and its subdomains.
    Empty/unset means no external URL is allowed.
    """
    raw = os.getenv("MCP_INGEST_ALLOWLIST", "")
    items = {part.strip().lower().rstrip(".") for part in raw.split(",") if part.strip()}
    return items
