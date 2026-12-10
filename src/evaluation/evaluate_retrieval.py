from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Iterable

from embeddings.local_embedder import LocalEmbedder
from evaluation.retrieval_metrics import (
    mean,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    unique_document_ranking,
)
from retrieval.bm25 import BM25
from retrieval.hybrid import reciprocal_rank_fusion
from retrieval.retriever import Retriever
from retrieval.vector_store import VectorStore


def iter_jsonl(path: Path) -> Iterable[dict]:
    with path.open("r", encoding="utf-8") as source:
        for line in source:
            if line.strip():
                yield json.loads(line)


def evaluate(
    index_path: Path,
    questions_path: Path,
    model_name: str,
    top_k: int,
    sample_size: int | None,
    seed: int,
    method: str,
) -> dict:
    store = VectorStore.load(index_path)
    needs_dense = method in {"dense", "hybrid"}
    needs_bm25 = method in {"bm25", "hybrid"}
    dense_retriever = Retriever(LocalEmbedder(model_name), store) if needs_dense else None
    bm25_retriever = BM25(store.records) if needs_bm25 else None
    questions = list(iter_jsonl(questions_path))
    if sample_size is not None and sample_size < len(questions):
        questions = random.Random(seed).sample(questions, sample_size)

    metrics = {"recall@5": [], "recall@10": [], "precision@5": [], "precision@10": [], "mrr": [], "ndcg@10": []}
    failures = []
    for question in questions:
        if method == "hybrid":
            assert dense_retriever is not None and bm25_retriever is not None
            candidate_count = max(top_k, 50)
            dense_results = dense_retriever.retrieve(question["question"], top_k=candidate_count)
            bm25_results = bm25_retriever.search(question["question"], top_k=candidate_count)
            results = reciprocal_rank_fusion([dense_results, bm25_results], top_k=max(top_k, 10))
        elif dense_retriever is not None:
            results = dense_retriever.retrieve(question["question"], top_k=max(top_k, 10))
        else:
            assert bm25_retriever is not None
            results = bm25_retriever.search(question["question"], top_k=max(top_k, 10))
        ranked = unique_document_ranking(results)
        relevant = question["relevant_document_ids"]
        metrics["recall@5"].append(recall_at_k(ranked, relevant, 5))
        metrics["recall@10"].append(recall_at_k(ranked, relevant, 10))
        metrics["precision@5"].append(precision_at_k(ranked, relevant, 5))
        metrics["precision@10"].append(precision_at_k(ranked, relevant, 10))
        metrics["mrr"].append(reciprocal_rank(ranked, relevant))
        metrics["ndcg@10"].append(ndcg_at_k(ranked, relevant, 10))
        if relevant[0] not in ranked:
            failures.append({"question_id": question["id"], "question": question["question"], "relevant_document_ids": relevant, "retrieved_document_ids": ranked[:top_k]})

    summary = {name: mean(values) for name, values in metrics.items()}
    summary.update({
        "questions_evaluated": len(questions),
        "top_k_evaluated": top_k,
        "seed": seed,
        "method": method,
    })
    return {"summary": summary, "failures": failures}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate document-level dense retrieval")
    parser.add_argument("--questions", required=True, type=Path)
    parser.add_argument("--index", required=True, type=Path)
    parser.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--sample", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--method", choices=("dense", "bm25", "hybrid"), default="dense")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    report = evaluate(args.index, args.questions, args.model, args.top_k, args.sample, args.seed, args.method)
    print(json.dumps(report["summary"], indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
