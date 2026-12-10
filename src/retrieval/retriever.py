from __future__ import annotations

from typing import Any

import numpy as np

from embeddings.embedder import Embedder
from retrieval.vector_store import VectorStore


class Retriever:
    def __init__(self, embedder: Embedder, store: VectorStore) -> None:
        self.embedder = embedder
        self.store = store

    def retrieve(self, question: str, top_k: int) -> list[dict[str, Any]]:
        query = np.asarray(self.embedder.embed_texts([question]), dtype=np.float32).reshape(-1)
        return self.store.search(query, top_k)
