from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

from embeddings.local_embedder import LocalEmbedder
from retrieval.bm25 import BM25
from retrieval.hybrid import reciprocal_rank_fusion
from retrieval.retriever import Retriever
from retrieval.vector_store import VectorStore


def iter_jsonl(path: Path) -> Iterable[dict]:
    with path.open("r", encoding="utf-8") as source:
        for line in source:
            if line.strip():
                yield json.loads(line)


def normalize(text: str) -> str:
    return " ".join(text.lower().split())


def analyze_failures(report_path: Path, questions_path: Path, index_path: Path, model_name: str, output_path: Path, method: str = "dense") -> dict:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    questions_by_id = {row["id"]: row for row in iter_jsonl(questions_path)}

    store = VectorStore.load(index_path)
    needs_dense = method in {"dense", "hybrid"}
    needs_bm25 = method in {"bm25", "hybrid"}
    retriever = Retriever(LocalEmbedder(model_name), store) if needs_dense else None
    bm25 = BM25(store.records) if needs_bm25 else None

    chunks_by_document: dict[str, list[dict]] = {}
    for record in store.records:
        chunks_by_document.setdefault(str(record["document_id"]), []).append(record)

    failures = []
    for failed in report["failures"]:
        question = questions_by_id.get(failed["question_id"])
        if question is None:
            continue

        relevant_id = str(question["relevant_document_ids"][0])
        candidate_count = min(50, len(store.records))
        if method == "hybrid":
            assert retriever is not None and bm25 is not None
            dense_results = retriever.retrieve(question["question"], top_k=candidate_count)
            bm25_results = bm25.search(question["question"], top_k=candidate_count)
            retrieved = reciprocal_rank_fusion([dense_results, bm25_results], top_k=candidate_count)
        elif method == "dense":
            assert retriever is not None
            retrieved = retriever.retrieve(question["question"], top_k=candidate_count)
        else:
            assert bm25 is not None
            retrieved = bm25.search(question["question"], top_k=candidate_count)
        relevant_chunk_positions = []
        for position, result in enumerate(retrieved, start=1):
            if str(result["document_id"]) == relevant_id:
                relevant_chunk_positions.append({
                    "rank": position,
                    "chunk_id": result["id"],
                    "chunk_index": result["chunk_index"],
                    "score": result["score"],
                })

        relevant_chunks = chunks_by_document.get(relevant_id, [])
        normalized_answers = [normalize(answer) for answer in question.get("answers", [])]
        answer_in_relevant_chunks = []
        for answer, normalized_answer in zip(question.get("answers", []), normalized_answers):
            answer_in_relevant_chunks.append({
                "answer": answer,
                "found_in_a_chunk": any(normalized_answer in normalize(chunk["text"]) for chunk in relevant_chunks),
            })

        failures.append({
            "question_id": question["id"],
            "question": question["question"],
            "answers": question.get("answers", []),
            "relevant_document_id": relevant_id,
            "relevant_chunk_count": len(relevant_chunks),
            "relevant_chunk_indexes": sorted(chunk["chunk_index"] for chunk in relevant_chunks),
            "answer_in_relevant_chunks": answer_in_relevant_chunks,
            "relevant_chunks_in_top_50": relevant_chunk_positions,
            "top_chunks": [
                {
                    "rank": result["rank"],
                    "chunk_id": result["id"],
                    "document_id": result["document_id"],
                    "chunk_index": result["chunk_index"],
                    "score": result["score"],
                    "text_preview": result["text"][:300],
                }
                for result in retrieved[:10]
            ],
        })

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps({
        "summary": report.get("summary", {}),
        "failure_count": len(failures),
        "failures": failures,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"failure_count": len(failures), "output": str(output_path)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Expand retrieval failures with chunk and score evidence")
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--questions", required=True, type=Path)
    parser.add_argument("--index", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--method", choices=("dense", "bm25", "hybrid"), default="dense")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(analyze_failures(args.report, args.questions, args.index, args.model, args.output, args.method), indent=2))
