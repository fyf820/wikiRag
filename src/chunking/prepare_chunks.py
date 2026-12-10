"""Prepare normalized documents for retrieval."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

from chunking.chunker import chunk_document, iter_documents


def write_jsonl(path: Path, rows: Iterable[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def prepare_chunks(input_path: Path, output_path: Path, chunk_size: int, overlap: int) -> int:
    def chunks() -> Iterable[dict]:
        for document in iter_documents(str(input_path)):
            yield from chunk_document(document, chunk_size=chunk_size, overlap=overlap)

    return write_jsonl(output_path, chunks())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create chunks from normalized JSONL documents")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--chunk-size", type=int, default=800)
    parser.add_argument("--overlap", type=int, default=100)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    count = prepare_chunks(args.input, args.output, args.chunk_size, args.overlap)
    print(f"Wrote {count} chunks to {args.output}")


if __name__ == "__main__":
    main()
