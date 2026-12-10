"""Lazy initialization of shared resources.

The vector store, embedder, and Ollama generator are created on first use
so importing this module doesn't load heavy models up front.
"""

from __future__ import annotations

from embeddings.local_embedder import LocalEmbedder
from generation.ollama import OllamaGenerator
from retrieval.vector_store import VectorStore

from .config import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_INDEX_PATH,
    DEFAULT_OLLAMA_MODEL,
)

_store: VectorStore | None = None
_embedder: LocalEmbedder | None = None
_ollama: OllamaGenerator | None = None


def _get_store() -> VectorStore:
    """Lazy-load the vector store index."""
    global _store
    if _store is None:
        _store = VectorStore.load(DEFAULT_INDEX_PATH)
    return _store


def _get_embedder() -> LocalEmbedder:
    """Lazy-load the embedding model."""
    global _embedder
    if _embedder is None:
        _embedder = LocalEmbedder(DEFAULT_EMBEDDING_MODEL)
    return _embedder


def _get_ollama() -> OllamaGenerator:
    """Lazy-load the Ollama generator."""
    global _ollama
    if _ollama is None:
        _ollama = OllamaGenerator(model=DEFAULT_OLLAMA_MODEL)
    return _ollama
