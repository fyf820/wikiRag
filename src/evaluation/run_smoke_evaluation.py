from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from embeddings.local_embedder import LocalEmbedder
from evaluation.retrieval_metrics import (
    mean,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    unique_document_ranking,
)
from generation.answer_generator import RetrievedContext
from generation.local_rag import expand_retrieved_documents, to_contexts
from generation.ollama import OllamaGenerator
from retrieval.bm25 import BM25
from retrieval.hybrid import reciprocal_rank_fusion
from retrieval.reranker import CrossEncoderReranker
from retrieval.retriever import Retriever
from retrieval.vector_store import VectorStore


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SAMPLE = ROOT / "data" / "eval" / "samples" / "smoke-v1.json"
DEFAULT_LABELS = ROOT / "data" / "eval" / "samples" / "smoke-v1-relevance.json"
DEFAULT_QUESTIONS = ROOT / "data" / "eval" / "neural-bridge__rag-dataset-12000-test-eval.jsonl"
DEFAULT_INDEX = ROOT / "data" / "indexes" / "test-baseline"
DEFAULT_OUTPUT_DIR = ROOT / "data" / "eval" / "runs"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_OLLAMA_MODEL = "qwen2.5:7b"
ABSTENTION_PATTERN = re.compile(
    r"\b(?:cannot|can't|couldn't verify|could not verify|unable to|not enough|"
    r"insufficient|evidence\s+is\s+missing|"
    r"not provided|not specified|"
    r"does not contain|doesn't contain|not mentioned|no evidence)\b",
    flags=re.IGNORECASE,
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def _load_cases(sample_path: Path, labels_path: Path, questions_path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    sample = json.loads(sample_path.read_text(encoding="utf-8"))
    labels = json.loads(labels_path.read_text(encoding="utf-8"))
    questions = {str(row["id"]): row for row in _read_jsonl(questions_path)}
    manifest_ids = [str(case["id"]) for case in sample["case_ids"]]
    label_rows = labels["cases"]
    labels_by_id = {str(row["question_id"]): row for row in label_rows}

    if len(manifest_ids) != sample["case_count"] or len(set(manifest_ids)) != len(manifest_ids):
        raise ValueError("Smoke manifest has an inconsistent count or duplicate case IDs.")
    if len(labels_by_id) != len(label_rows) or set(labels_by_id) != set(manifest_ids):
        raise ValueError("Relevance labels must contain exactly one entry for every smoke case.")
    missing_questions = set(manifest_ids) - set(questions)
    if missing_questions:
        raise ValueError(f"Smoke cases are missing from the question dataset: {sorted(missing_questions)}")

    cases = []
    for question_id in manifest_ids:
        question = questions[question_id]
        label = labels_by_id[question_id]
        if label["judgment"] not in {"relevant", "not_relevant", "uncertain"}:
            raise ValueError(f"Unsupported relevance judgment for {question_id}: {label['judgment']!r}")
        relevant_document_ids = (
            [str(label["candidate_document_id"])]
            if label["judgment"] == "relevant"
            else []
        )
        cases.append({
            "id": question_id,
            "stratum": next(case["stratum"] for case in sample["case_ids"] if str(case["id"]) == question_id),
            "question": str(question["question"]),
            "expected_answers": question.get("answers", []),
            "relevance_judgment": label["judgment"],
            "relevance_confidence": label.get("confidence"),
            "relevant_document_ids": relevant_document_ids,
        })

    return cases, {
        "sample_id": sample["sample_id"],
        "source_split": sample["source_split"],
        "relevance_labels_status": labels["status"],
        "human_confirmation_required": labels["human_confirmation_required"],
        "second_pass_audit": labels.get("second_pass_audit"),
    }


def _result_reference(result: dict[str, Any]) -> dict[str, Any]:
    return {
        "rank": int(result["rank"]),
        "document_id": str(result["document_id"]),
        "chunk_id": str(result["id"]),
        "score": float(result["score"]),
    }


def _context_record(context: RetrievedContext) -> dict[str, Any]:
    return {
        "citation_id": context.citation_id,
        "document_id": context.document_id,
        "chunk_id": context.chunk_id,
        "rank": context.rank,
        "score": context.score,
        "text": context.text,
    }


def _prompt_source_fingerprints() -> dict[str, str]:
    prompt_files = (
        ROOT / "src" / "generation" / "answer_generator.py",
        ROOT / "src" / "generation" / "ollama.py",
    )
    return {
        str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in prompt_files
    }


def _new_metric_lists() -> dict[str, list[float]]:
    return {
        "recall@5": [],
        "recall@10": [],
        "precision@5": [],
        "precision@10": [],
        "mrr": [],
        "ndcg@10": [],
    }


def _evaluate_case(
    case: dict[str, Any],
    dense_retriever: Retriever,
    bm25_retriever: BM25,
    generator: OllamaGenerator | None,
    reranker: CrossEncoderReranker | None,
    candidate_count: int,
    top_k: int,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, list[float]]]:
    started = time.perf_counter()
    dense_started = time.perf_counter()
    dense_results = dense_retriever.retrieve(case["question"], top_k=candidate_count)
    dense_retrieval_seconds = time.perf_counter() - dense_started
    bm25_started = time.perf_counter()
    bm25_results = bm25_retriever.search(case["question"], top_k=candidate_count)
    bm25_retrieval_seconds = time.perf_counter() - bm25_started
    fusion_started = time.perf_counter()
    if reranker is None:
        fused_candidates = reciprocal_rank_fusion(
            [dense_results, bm25_results],
            top_k=candidate_count,
        )
        fusion_seconds = time.perf_counter() - fusion_started
        reranker_seconds = 0.0
    else:
        candidate_pool = reciprocal_rank_fusion(
            [dense_results, bm25_results],
            top_k=len(dense_results) + len(bm25_results),
        )
        fusion_seconds = time.perf_counter() - fusion_started
        reranker_started = time.perf_counter()
        fused_candidates = reranker.rerank(case["question"], candidate_pool)
        reranker_seconds = time.perf_counter() - reranker_started
    final_results = fused_candidates[:top_k]
    expansion_started = time.perf_counter()
    expanded_results = expand_retrieved_documents(final_results, dense_retriever.store.records)
    contexts = to_contexts(expanded_results)
    context_expansion_seconds = time.perf_counter() - expansion_started
    retrieval_seconds = time.perf_counter() - started

    ranked_documents = unique_document_ranking(fused_candidates)
    relevant_documents = case["relevant_document_ids"]
    metrics = _new_metric_lists()
    if relevant_documents:
        metrics["recall@5"].append(recall_at_k(ranked_documents, relevant_documents, 5))
        metrics["recall@10"].append(recall_at_k(ranked_documents, relevant_documents, 10))
        metrics["precision@5"].append(precision_at_k(ranked_documents, relevant_documents, 5))
        metrics["precision@10"].append(precision_at_k(ranked_documents, relevant_documents, 10))
        metrics["mrr"].append(reciprocal_rank(ranked_documents, relevant_documents))
        metrics["ndcg@10"].append(ndcg_at_k(ranked_documents, relevant_documents, 10))

    context_document_ids = list(dict.fromkeys(context.document_id for context in contexts))
    retrieval_record = {
        "question_id": case["id"],
        "stratum": case["stratum"],
        "question": case["question"],
        "relevance_judgment": case["relevance_judgment"],
        "relevance_confidence": case["relevance_confidence"],
        "relevant_document_ids": relevant_documents,
        "dense_candidates": [_result_reference(result) for result in dense_results],
        "bm25_candidates": [_result_reference(result) for result in bm25_results],
        "fused_candidates": [_result_reference(result) for result in fused_candidates],
        "generation_document_ids": context_document_ids,
        "candidate_coverage": bool(set(relevant_documents) & set(ranked_documents)),
        "top_k_coverage": bool(set(relevant_documents) & set(unique_document_ranking(final_results))),
        "generation_context_coverage": bool(set(relevant_documents) & set(context_document_ids)),
        "dense_retrieval_latency_seconds": dense_retrieval_seconds,
        "bm25_retrieval_latency_seconds": bm25_retrieval_seconds,
        "fusion_latency_seconds": fusion_seconds,
        "reranker_latency_seconds": reranker_seconds,
        "context_expansion_latency_seconds": context_expansion_seconds,
        "retrieval_latency_seconds": retrieval_seconds,
    }

    answer_started = time.perf_counter()
    generation_error = None
    generated = None
    if generator is not None:
        try:
            generated = generator.generate(case["question"], contexts)
        except RuntimeError as error:
            generation_error = {
                "type": type(error).__name__,
                "message": str(error),
            }
    answer_seconds = (
        time.perf_counter() - answer_started if generator is not None else 0.0
    )
    answer_record = {
        "question_id": case["id"],
        "stratum": case["stratum"],
        "question": case["question"],
        "reference": {
            "expected_answers": case["expected_answers"],
            "relevant_document_ids": relevant_documents,
            "relevance_judgment": case["relevance_judgment"],
        },
        "generation_contexts": [_context_record(context) for context in contexts],
        "generation_status": (
            "skipped" if generator is None
            else "failed" if generated is None
            else "succeeded"
        ),
        "generation_skip_reason": "retrieval_only" if generator is None else None,
        "generation_error": generation_error,
        "answer": None if generated is None else generated.answer,
        "citations": [
            {
                "citation_id": citation.id,
                "document_id": citation.document_id,
                "chunk_id": citation.chunk_id,
            }
            for citation in (generated.citations if generated is not None else [])
        ],
        "invalid_citation_ids": (
            list(generated.invalid_citations) if generated is not None else None
        ),
        "unsupported_citation_ids": (
            list(generated.unsupported_citations) if generated is not None else None
        ),
        "completeness_warning": (
            generated.completeness_warning if generated is not None else None
        ),
        "automated_checks": None if generated is None else {
            "non_empty_answer": bool(generated.answer.strip()),
            "abstention_indicator_detected": bool(ABSTENTION_PATTERN.search(generated.answer)),
            "all_citations_map_to_contexts": not generated.invalid_citations,
            "citation_count": len(generated.citations),
        },
        "answer_latency_seconds": answer_seconds,
        "human_review_status": "pending",
    }
    return retrieval_record, answer_record, metrics


def _run_insufficient_evidence(generator: OllamaGenerator, fixture_path: Path) -> dict[str, Any]:
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    contexts = [
        RetrievedContext(
            citation_id=position,
            document_id=str(context["document_id"]),
            chunk_id=str(context["chunk_id"]),
            text=str(context["text"]),
        )
        for position, context in enumerate(fixture["contexts"], start=1)
    ]
    started = time.perf_counter()
    generated = generator.generate(fixture["question"], contexts)
    answer = generated.answer
    return {
        "fixture_id": fixture["fixture_id"],
        "question": fixture["question"],
        "expected_behavior": fixture["expected_behavior"],
        "answer": answer,
        "citations": [
            {"citation_id": citation.id, "document_id": citation.document_id, "chunk_id": citation.chunk_id}
            for citation in generated.citations
        ],
        "invalid_citation_ids": list(generated.invalid_citations),
        "unsupported_citation_ids": list(generated.unsupported_citations),
        "automated_abstention_indicator_detected": bool(ABSTENTION_PATTERN.search(answer)),
        "latency_seconds": time.perf_counter() - started,
        "human_review_status": "pending",
    }


def run_evaluation(
    *,
    sample_path: Path,
    labels_path: Path,
    questions_path: Path,
    index_path: Path,
    output_dir: Path,
    embedding_model: str,
    ollama_model: str,
    top_k: int,
    candidate_count: int,
    run_id: str | None = None,
    reranker_model: str | None = None,
    retrieval_only: bool = False,
) -> Path:
    if top_k <= 0 or candidate_count < top_k:
        raise ValueError("Require candidate_count >= top_k > 0.")
    cases, sample_metadata = _load_cases(sample_path, labels_path, questions_path)
    run_timestamp = datetime.now(timezone.utc).isoformat()
    if run_id is None:
        run_id = "smoke-v1-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    if not re.fullmatch(r"[A-Za-z0-9._-]+", run_id):
        raise ValueError("Run ID may contain only letters, numbers, periods, underscores, and hyphens.")

    output_dir.mkdir(parents=True, exist_ok=True)
    retrieval_path = output_dir / f"{run_id}-retrieval.jsonl"
    answers_path = output_dir / f"{run_id}-answers.jsonl"
    summary_path = output_dir / f"{run_id}-summary.json"
    if any(path.exists() for path in (retrieval_path, answers_path, summary_path)):
        raise FileExistsError(f"Run output already exists for run ID {run_id!r}; choose a new run ID.")

    store = VectorStore.load(index_path)
    dense_retriever = Retriever(LocalEmbedder(embedding_model), store)
    bm25_retriever = BM25(store.records)
    generator = None if retrieval_only else OllamaGenerator(model=ollama_model, temperature=0.0)
    reranker = (
        CrossEncoderReranker(reranker_model)
        if reranker_model is not None
        else None
    )
    metric_values = _new_metric_lists()
    retrieval_coverage = Counter()
    answer_checks = Counter()
    generation_failures: list[dict[str, str]] = []
    retrieval_latencies: list[float] = []
    answer_latencies: list[float] = []
    relevance_counts = Counter(case["relevance_judgment"] for case in cases)

    with retrieval_path.open("x", encoding="utf-8") as retrieval_output, answers_path.open(
        "x", encoding="utf-8"
    ) as answer_output:
        for position, case in enumerate(cases, start=1):
            retrieval_record, answer_record, case_metrics = _evaluate_case(
                case,
                dense_retriever,
                bm25_retriever,
                generator,
                reranker,
                candidate_count,
                top_k,
            )
            retrieval_record["run_id"] = run_id
            answer_record["run_id"] = run_id
            retrieval_output.write(json.dumps(retrieval_record, ensure_ascii=False) + "\n")
            answer_output.write(json.dumps(answer_record, ensure_ascii=False) + "\n")
            retrieval_output.flush()
            answer_output.flush()

            for name, values in case_metrics.items():
                metric_values[name].extend(values)
            for name in (
                "candidate_coverage",
                "top_k_coverage",
                "generation_context_coverage",
            ):
                retrieval_coverage[name] += int(retrieval_record[name])
            if answer_record["generation_status"] == "failed":
                generation_failures.append({
                    "question_id": case["id"],
                    **answer_record["generation_error"],
                })
            elif answer_record["generation_status"] == "succeeded":
                answer_checks["non_empty_answer"] += int(answer_record["automated_checks"]["non_empty_answer"])
                answer_checks["abstention_cases"] += int(
                    answer_record["automated_checks"]["abstention_indicator_detected"]
                )
                answer_checks["invalid_citation_cases"] += int(bool(answer_record["invalid_citation_ids"]))
                answer_checks["unsupported_citation_cases"] += int(
                    bool(answer_record["unsupported_citation_ids"])
                )
                answer_checks["completeness_warning_cases"] += int(bool(answer_record["completeness_warning"]))
            else:
                answer_checks["skipped_cases"] += 1
            retrieval_latencies.append(retrieval_record["retrieval_latency_seconds"])
            answer_latencies.append(answer_record["answer_latency_seconds"])
            answer_duration = (
                "skipped"
                if generator is None
                else f"{answer_record['answer_latency_seconds']:.2f}s"
            )
            print(
                f"[{position}/{len(cases)}] {case['id']}: "
                f"retrieval={retrieval_record['retrieval_latency_seconds']:.2f}s, "
                f"answer={answer_duration}",
                flush=True,
            )

    fixture_path = sample_path.parent / "insufficient-evidence-v1.json"
    insufficient_evidence_result = (
        _run_insufficient_evidence(generator, fixture_path)
        if generator is not None
        else None
    )
    summary = {
        "run_id": run_id,
        "status": (
            "retrieval_only" if generator is None
            else "complete_with_generation_errors" if generation_failures
            else "complete"
        ),
        "created_at_utc": run_timestamp,
        "sample": sample_metadata,
        "configuration": {
            "retrieval_method": (
                "hybrid_rrf_cross_encoder_reranking"
                if reranker is not None
                else "hybrid_reciprocal_rank_fusion"
            ),
            "candidate_count_per_retriever": candidate_count,
            "top_k_for_generation": top_k,
            "rrf_constant": 60,
            "reranker_model": reranker_model,
            "embedding_model": embedding_model,
            "generation_provider": "not_run" if generator is None else "ollama",
            "ollama_model": ollama_model,
            "temperature": 0.0,
            "prompt_source_sha256": _prompt_source_fingerprints(),
            "index_path": str(index_path),
            "generation_references_used_as_input": False,
        },
        "case_count": len(cases),
        "relevance_judgment_counts": dict(relevance_counts),
        "retrieval_metric_case_count": len(metric_values["mrr"]),
        "retrieval_metrics": {name: mean(values) for name, values in metric_values.items()},
        "retrieval_coverage_counts": dict(retrieval_coverage),
        "answer_automated_check_counts": dict(answer_checks),
        "generation_failures": generation_failures,
        "mean_retrieval_latency_seconds": mean(retrieval_latencies),
        "mean_answer_latency_seconds": mean(answer_latencies),
        "insufficient_evidence_fixture": insufficient_evidence_result,
        "answer_quality_review": (
            "not_run" if generator is None else "pending_human_review"
        ),
        "answer_metrics_not_yet_judged": [
            "correctness",
            "groundedness",
            "faithfulness",
            "citation_precision",
            "citation_recall",
            "completeness",
        ],
        "output_files": {
            "retrieval": retrieval_path.name,
            "answers": answers_path.name,
        },
    }
    with summary_path.open("x", encoding="utf-8") as summary_output:
        json.dump(summary, summary_output, ensure_ascii=False, indent=2)
        summary_output.write("\n")
    print(f"Completed smoke evaluation: {run_id}", flush=True)
    print(json.dumps(summary["retrieval_metrics"], indent=2), flush=True)
    print(f"Summary: {summary_path}", flush=True)
    return summary_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the fixed retrieval and answer smoke evaluation.")
    parser.add_argument("--sample", type=Path, default=DEFAULT_SAMPLE)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--ollama-model", default=DEFAULT_OLLAMA_MODEL)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--candidate-count", type=int, default=50)
    parser.add_argument("--reranker-model")
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Skip Ollama answer generation and write selected contexts for online evaluation.",
    )
    parser.add_argument("--run-id")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    run_evaluation(
        sample_path=args.sample,
        labels_path=args.labels,
        questions_path=args.questions,
        index_path=args.index,
        output_dir=output_dir,
        embedding_model=args.embedding_model,
        ollama_model=args.ollama_model,
        top_k=args.top_k,
        candidate_count=args.candidate_count,
        run_id=args.run_id,
        reranker_model=args.reranker_model,
        retrieval_only=args.retrieval_only,
    )


if __name__ == "__main__":
    main()
