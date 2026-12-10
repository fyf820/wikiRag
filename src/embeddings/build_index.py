from __future__ import annotations

import argparse
import json
from pathlib import Path

from embeddings.local_embedder import LocalEmbedder
from retrieval.vector_store import VectorStore


def iter_chunks(path: Path):
    with path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON in {path} at line {line_number}") from error


def build_index(chunks_path: Path, output_path: Path, model_name: str, batch_size: int) -> int:
    embedder = LocalEmbedder(model_name)
    chunks = list(iter_chunks(chunks_path))
    required = {"id", "document_id", "chunk_index", "text"}
    for row in chunks:
        missing = required - row.keys()
        if missing:
            raise ValueError(f"Chunk is missing required fields: {sorted(missing)}")
    vectors = embedder.embed_texts([row["text"] for row in chunks], batch_size=batch_size)
    store = VectorStore()
    store.add(chunks, vectors)
    store.save(output_path, {
        "embedding_model": model_name,
        "chunk_count": len(chunks),
        "chunks_path": str(chunks_path),
    })
    return len(chunks)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a dense retrieval index")
    parser.add_argument("--chunks", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--batch-size", type=int, default=64)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    count = build_index(args.chunks, args.output, args.model, args.batch_size)
    print(f"Indexed {count} chunks in {args.output}")
