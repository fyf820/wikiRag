from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from embeddings.local_embedder import LocalEmbedder
from generation.answer_generator import RetrievedContext
from generation.ollama import OllamaGenerator
from retrieval.bm25 import BM25
from retrieval.hybrid import reciprocal_rank_fusion
from retrieval.reranker import CrossEncoderReranker
from retrieval.retriever import Retriever
from retrieval.vector_store import VectorStore
from tracing import configure_tracing, span

DEFAULT_INDEX = "data/indexes/test-baseline"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_OLLAMA_MODEL = "qwen2.5:7b"
REFERENCE_METADATA_FIELDS = {
    "answer",
    "answers",
    "expected_answer",
    "expected_answers",
    "ground_truth",
    "ground-truth",
    "prompt",
    "query",
    "question",
    "reference_answer",
    "reference_answers",
    "response",
}


def _without_reference_metadata(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: _without_reference_metadata(item)
            for key, item in value.items()
            if str(key).casefold() not in REFERENCE_METADATA_FIELDS
        }
    if isinstance(value, list):
        return [_without_reference_metadata(item) for item in value]
    return value


def expand_retrieved_documents(
    results: list[dict],
    records: list[dict],
    document_id: str | None = None,
) -> list[dict]:
    if document_id is None and results:
        document_id = str(results[0]["document_id"])
    expanded_results = list(results)
    seen_ids = {str(result["id"]) for result in expanded_results}

    for record in records:
        if str(record["document_id"]) != document_id:
            continue
        record_id = str(record["id"])
        if record_id not in seen_ids:
            expanded_results.append({
                **record,
                "rank": len(expanded_results) + 1,
                "score": 0.0,
            })
            seen_ids.add(record_id)

    return expanded_results


def to_contexts(results: list[dict]) -> list[RetrievedContext]:
    grouped: dict[str, list[dict]] = {}
    document_order: list[str] = []
    for result in results:
        document_id = str(result["document_id"])
        if document_id not in grouped:
            grouped[document_id] = []
            document_order.append(document_id)
        grouped[document_id].append(result)

    merged_results = []
    for document_id in document_order:
        document_results = sorted(
            grouped[document_id],
            key=lambda result: (
                int(result.get("chunk_index", result.get("rank", 0))),
                str(result.get("id", "")),
            ),
        )
        primary = document_results[0]
        text_parts = []
        seen_text = set()
        for result in document_results:
            text = str(result["text"]).strip()
            if text and text not in seen_text:
                text_parts.append(text)
                seen_text.add(text)
        merged_results.append({
            **primary,
            "text": "\n\n".join(text_parts),
        })

    return [
        RetrievedContext(
            citation_id=position,
            document_id=str(result["document_id"]),
            chunk_id=str(result["id"]),
            text=str(result["text"]),
            metadata=_without_reference_metadata({
                key: value
                for key, value in result.items()
                if key not in {"id", "document_id", "text", "score", "rank"}
            }),
            score=result.get("score"),
            rank=result.get("rank", position),
        )
        for position, result in enumerate(merged_results, start=1)
    ]


def answer_question(
    question: str,
    index_path: str,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    ollama_model: str = DEFAULT_OLLAMA_MODEL,
    top_k: int = 10,
    candidate_count: int = 50,
    reranker_model: str | None = None,
    run_id: str | None = None,
    case_id: str | None = None,
) -> tuple[list[RetrievedContext], object]:
    configure_tracing()
    answer_attributes: dict[str, Any] = {
        "rag.retrieval.top_k": top_k,
        "rag.retrieval.candidate_count": candidate_count,
        "rag.reranker.enabled": reranker_model is not None,
        "rag.embedding.model": embedding_model,
        "rag.generation.provider": "ollama",
        "rag.generation.model": ollama_model,
    }
    if run_id is not None:
        answer_attributes["rag.eval.run_id"] = run_id
    if case_id is not None:
        answer_attributes["rag.eval.case_id"] = case_id
    with span("rag.answer", answer_attributes) as answer_span:
        store = VectorStore.load(Path(index_path))
        dense_retriever = Retriever(LocalEmbedder(embedding_model), store)
        bm25_retriever = BM25(store.records)

        with span("rag.retrieval.dense", {"rag.retrieval.requested_top_k": candidate_count}) as dense_span:
            dense_results = dense_retriever.retrieve(question, candidate_count)
            if dense_span is not None:
                dense_span.set_attribute("rag.retrieval.result_count", len(dense_results))
                dense_span.set_attribute(
                    "rag.retrieval.source_ids",
                    [str(result.get("id", "")) for result in dense_results],
                )
        with span("rag.retrieval.bm25", {"rag.retrieval.requested_top_k": candidate_count}) as bm25_span:
            bm25_results = bm25_retriever.search(question, candidate_count)
            if bm25_span is not None:
                bm25_span.set_attribute("rag.retrieval.result_count", len(bm25_results))
                bm25_span.set_attribute(
                    "rag.retrieval.source_ids",
                    [str(result.get("id", "")) for result in bm25_results],
                )
        if reranker_model is None:
            with span("rag.retrieval.rrf_fusion", {"rag.retrieval.top_k": top_k}) as fusion_span:
                fused_results = reciprocal_rank_fusion(
                    [dense_results, bm25_results],
                    top_k=top_k,
                )
                if fusion_span is not None:
                    fusion_span.set_attribute("rag.retrieval.result_count", len(fused_results))
        else:
            with span("rag.retrieval.rrf_fusion", {
                "rag.retrieval.candidate_pool_size": len(dense_results) + len(bm25_results),
            }) as fusion_span:
                candidate_pool = reciprocal_rank_fusion(
                    [dense_results, bm25_results],
                    top_k=len(dense_results) + len(bm25_results),
                )
                if fusion_span is not None:
                    fusion_span.set_attribute("rag.retrieval.result_count", len(candidate_pool))
            with span("rag.retrieval.cross_encoder", {
                "rag.reranker.model": reranker_model,
                "rag.retrieval.candidate_count": len(candidate_pool),
            }) as rerank_span:
                fused_results = CrossEncoderReranker(reranker_model).rerank(
                    question,
                    candidate_pool,
                )[:top_k]
                if rerank_span is not None:
                    rerank_span.set_attribute("rag.retrieval.result_count", len(fused_results))

        with span("rag.context.prepare") as context_span:
            complete_results = expand_retrieved_documents(fused_results, store.records)
            contexts = to_contexts(complete_results)
            if context_span is not None:
                context_span.set_attribute("rag.context.count", len(contexts))
                context_span.set_attribute(
                    "rag.context.source_ids",
                    [context.document_id for context in contexts],
                )
                context_span.set_attribute(
                    "rag.context.chunk_ids",
                    [context.chunk_id for context in contexts],
                )

        with span("rag.generation") as generation_span:
            answer = OllamaGenerator(model=ollama_model).generate(question, contexts)
            if generation_span is not None:
                generation_span.set_attribute("rag.generation.citation_count", len(answer.citations))
                generation_span.set_attribute(
                    "rag.generation.invalid_citation_count",
                    len(answer.invalid_citations),
                )
                generation_span.set_attribute(
                    "rag.generation.unsupported_citation_count",
                    len(answer.unsupported_citations),
                )
        if answer_span is not None:
            answer_span.set_attribute("rag.answer.status", "ok")
        return contexts, answer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Answer a question using local hybrid retrieval and Ollama")
    parser.add_argument("question")
    parser.add_argument("--index", default=DEFAULT_INDEX)
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--ollama-model", default=DEFAULT_OLLAMA_MODEL)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--candidate-count", type=int, default=50)
    parser.add_argument("--reranker-model")
    parser.add_argument("--run-id", default=None, help="Evaluation run ID to attach to trace spans")
    parser.add_argument("--case-id", default=None, help="Evaluation case ID to attach to trace spans")
    return parser.parse_args()


def main() -> None:
    from tracing import configure_tracing, flush

    configure_tracing()

    args = parse_args()
    contexts, answer = answer_question(
        args.question,
        args.index,
        args.embedding_model,
        args.ollama_model,
        args.top_k,
        args.candidate_count,
        args.reranker_model,
        run_id=args.run_id,
        case_id=args.case_id,
    )
    print("\nAnswer:\n")
    print(answer.answer)

    print("\nSources:\n")
    for citation in answer.citations:
        print(f"[{citation.id}] {citation.document_id} / {citation.chunk_id}")
        print(citation.text)
        print()

    if answer.invalid_citations:
        print(f"Invalid citations removed: {answer.invalid_citations}")

    flush()


if __name__ == "__main__":
    main()
