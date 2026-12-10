from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


class VectorStore:
    def __init__(self) -> None:
        self.vectors = np.empty((0, 0), dtype=np.float32)
        self.records: list[dict[str, Any]] = []

    def add(self, records: list[dict[str, Any]], vectors: np.ndarray) -> None:
        if len(records) != len(vectors):
            raise ValueError("records and vectors must have the same length")
        self.records = records
        self.vectors = np.asarray(vectors, dtype=np.float32)

    def search(self, query_vector: np.ndarray, top_k: int) -> list[dict[str, Any]]:
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")
        if not len(self.records):
            return []
        vectors = self.vectors.astype(np.float32, copy=False)
        vector_norms = np.linalg.norm(vectors, axis=1)
        if np.any(vector_norms == 0):
            raise ValueError("stored vectors must have non-zero norm")
        query = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        query_norm = np.linalg.norm(query)
        if query_norm == 0:
            raise ValueError("query vector must have non-zero norm")
        if vectors.shape[1] != query.shape[0]:
            raise ValueError("query and stored vectors have different dimensions")
        scores = (vectors @ query) / (vector_norms * query_norm)
        count = min(top_k, len(self.records))
        if count == len(self.records):
            indices = list(range(len(self.records)))
        else:
            indices = np.argpartition(scores, -count)[-count:].tolist()
        indices = sorted(indices, key=lambda i: (-float(scores[i]), i))[:count]
        return [
            {**self.records[index], "score": float(scores[index]), "rank": rank}
            for rank, index in enumerate(indices, start=1)
        ]

    def save(self, path: Path, metadata: dict[str, Any]) -> None:
        path.mkdir(parents=True, exist_ok=True)
        np.save(path / "vectors.npy", self.vectors)
        (path / "records.jsonl").write_text(
            "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in self.records),
            encoding="utf-8",
        )
        (path / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "VectorStore":
        store = cls()
        store.vectors = np.load(path / "vectors.npy")
        store.records = [
            json.loads(line)
            for line in (path / "records.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if len(store.records) != len(store.vectors):
            raise ValueError("stored records and vectors have different lengths")
        return store
