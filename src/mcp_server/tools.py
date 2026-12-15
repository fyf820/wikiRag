"""MCP tool implementations.

Each function wraps existing ragAgent modules so the MCP server does not
introduce a duplicate RAG backend. Import the function you want to change
and edit it here �?" no need to touch server.py.

Dependencies:
    - retrieval.*  : hybrid search, BM25, vector store
    - embeddings.* : LocalEmbedder
    - generation.* : OllamaGenerator, RetrievedContext
    - chunking.*   : chunk_text (800/100 baseline)
    - auth.*       : require_auth decorator + tool-level permissions
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from chunking.chunker import chunk_document
from embeddings.local_embedder import LocalEmbedder
from generation.answer_generator import RetrievedContext
from generation.ollama import OllamaGenerator
from retrieval.bm25 import BM25
from retrieval.hybrid import reciprocal_rank_fusion
from retrieval.vector_store import VectorStore

from .auth import require_auth
from .config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DEFAULT_INDEX_PATH,
    INDEXES_DIR,
    MCP_ENABLE_WRITE_TOOLS,
    SUMMARIZE_MAX_CONTEXT_CHARS,
)
from .models import (
    GetDocInput,
    GetDocOutput,
    IngestUrlInput,
    IngestUrlOutput,
    ListCollectionsInput,
    ListCollectionsOutput,
    SearchDocsInput,
    SearchDocsOutput,
    SummarizeInput,
    SummarizeOutput,
)
from .safety import McpToolError, audit_event, fetch_url_text
from .state import _get_embedder, _get_ollama, _get_store


def _require_write_tools_enabled(tool_name: str) -> None:
    if not MCP_ENABLE_WRITE_TOOLS:
        raise McpToolError(
            "write_tools_disabled",
            f"{tool_name} is disabled by default. Set MCP_ENABLE_WRITE_TOOLS=1 only in a trusted environment after review.",
        )


# ---------------------------------------------------------------------------
# search_docs  (read)
# ---------------------------------------------------------------------------

@require_auth("search_docs")
async def search_docs(input: SearchDocsInput) -> SearchDocsOutput:
    """Search the knowledge base using hybrid retrieval (dense + BM25 + RRF)."""
    try:
        store = _get_store()
        embedder = _get_embedder()

        # Dense retrieval: embed the query and search the vector store
        query_vector = np.asarray(
            embedder.embed_texts([input.query]), dtype=np.float32
        ).reshape(-1)
        dense_results = store.search(query_vector, input.top_k * 2)

        # BM25 retrieval over the same record set
        bm25 = BM25(store.records)
        bm25_results = bm25.search(input.query, input.top_k * 2)

        # Reciprocal Rank Fusion (constant 60, matching the project baseline)
        fused = reciprocal_rank_fusion(
            [dense_results, bm25_results],
            top_k=input.top_k,
        )

        # Format results with provenance preserved
        results = []
        for result in fused:
            results.append({
                "id": str(result.get("id", "")),
                "document_id": str(result.get("document_id", "")),
                "chunk_id": str(result.get("id", "")),
                "text": str(result.get("text", "")),
                "score": float(result.get("score", 0.0)),
                "rank": int(result.get("rank", 0)),
                "metadata": {
                    k: v for k, v in result.items()
                    if k not in {"id", "document_id", "text", "score", "rank"}
                },
            })
        audit_event("search_docs", "ok", query_len=len(input.query), top_k=input.top_k, result_count=len(results))
        return SearchDocsOutput(results=results)
    except McpToolError:
        audit_event("search_docs", "error", query_len=len(input.query), top_k=input.top_k)
        raise
    except Exception as exc:  # noqa: BLE001
        audit_event("search_docs", "error", query_len=len(input.query), top_k=input.top_k, error_type=type(exc).__name__)
        raise McpToolError("search_failed", "Search failed") from exc


# ---------------------------------------------------------------------------
# get_doc  (read)
# ---------------------------------------------------------------------------

@require_auth("get_doc")
async def get_doc(input: GetDocInput) -> GetDocOutput:
    """Retrieve a full document by id."""
    try:
        store = _get_store()

        # First try to match by document_id (parent document), then by id (chunk)
        matched_record = None
        for record in store.records:
            if str(record.get("document_id", "")) == input.doc_id:
                matched_record = record
                break
        if matched_record is None:
            for record in store.records:
                if str(record.get("id", "")) == input.doc_id:
                    matched_record = record
                    break

        if matched_record is not None:
            audit_event("get_doc", "ok", doc_id=input.doc_id)
            return GetDocOutput(
                doc_id=input.doc_id,
                text=str(matched_record.get("text", "")),
                metadata={
                    k: v for k, v in matched_record.items()
                    if k not in {"id", "document_id", "text"}
                },
            )

        audit_event("get_doc", "not_found", doc_id=input.doc_id)
        raise McpToolError("doc_not_found", "Document not found", details={"doc_id": input.doc_id})
    except McpToolError:
        raise
    except Exception as exc:  # noqa: BLE001
        audit_event("get_doc", "error", doc_id=input.doc_id, error_type=type(exc).__name__)
        raise McpToolError("get_doc_failed", "Document lookup failed") from exc


# ---------------------------------------------------------------------------
# list_collections  (read)
# ---------------------------------------------------------------------------

@require_auth("list_collections")
async def list_collections(_input: ListCollectionsInput) -> ListCollectionsOutput:
    """List available document collections/indexes."""
    try:
        collections = []
        if INDEXES_DIR.exists():
            for entry in sorted(INDEXES_DIR.iterdir()):
                if entry.is_dir() and (entry / "vectors.npy").exists() and (entry / "records.jsonl").exists():
                    collections.append(entry.name)
        audit_event("list_collections", "ok", collection_count=len(collections))
        return ListCollectionsOutput(collections=collections)
    except Exception as exc:  # noqa: BLE001
        audit_event("list_collections", "error", error_type=type(exc).__name__)
        raise McpToolError("list_collections_failed", "Failed to list collections") from exc


# ---------------------------------------------------------------------------
# ingest_url  (write)
# ---------------------------------------------------------------------------

@require_auth("ingest_url")
async def ingest_url(input: IngestUrlInput) -> IngestUrlOutput:
    """Ingest a URL into the knowledge base (disabled by default).

    Safety controls (when enabled): MCP_ENABLE_WRITE_TOOLS=1, host allowlist,
    http/https only, private-network blocking, redirect revalidation, timeout,
    max response size, and audit logging. This is still not a hardened
    production ingestion pipeline.
    """
    _require_write_tools_enabled("ingest_url")
    audit_event("ingest_url", "start", url=input.url)

    try:
        final_url, html = fetch_url_text(input.url)
    except McpToolError as exc:
        audit_event("ingest_url", "blocked", url=input.url, code=exc.code)
        raise

    # Crude HTML-to-text conversion (strip tags and collapse whitespace)
    text = re.sub(r"<[^>]+>", " ", html)
    text = re.sub(r"\s+", " ", text).strip()

    if not text:
        audit_event("ingest_url", "error", url=input.url, code="no_extractable_text")
        raise McpToolError("no_extractable_text", "No extractable text found at URL")

    # Chunk using the project's existing chunk_document (paragraph-aware,
    # 800 chars / 100 overlap baseline). Produces proper document records.
    base_id = f"ingest-{abs(hash(final_url))}"
    document = {
        "id": base_id,
        "text": text,
        "source_dataset": "ingest_url",
        "source_split": "ingest",
        "source_row": 0,
        "metadata": {"source_url": final_url},
    }
    chunk_dicts = chunk_document(document, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP)

    # Embed chunks
    embedder = _get_embedder()
    chunk_texts = [chunk["text"] for chunk in chunk_dicts]
    vectors = embedder.embed_texts(chunk_texts)

    # Build chunk records for the vector store
    store = _get_store()
    records = []
    for chunk in chunk_dicts:
        records.append({
            "id": chunk["id"],
            "document_id": chunk["document_id"],
            "chunk_index": chunk["chunk_index"],
            "text": chunk["text"],
            "source_url": final_url,
            "metadata": {
                **chunk.get("metadata", {}),
                "source_url": final_url,
                "chunk_index": chunk["chunk_index"],
            },
        })

    # Add to the in-memory store and persist to disk
    store.add(records, vectors)
    store.save(DEFAULT_INDEX_PATH, {"source": "ingest_url", "url": final_url})

    audit_event("ingest_url", "ok", url=input.url, final_url=final_url, chunks_created=len(chunk_dicts))
    return IngestUrlOutput(
        url=final_url,
        doc_id=base_id,
        chunks_created=len(chunk_dicts),
        status="ok",
    )


# ---------------------------------------------------------------------------
# summarize  (write)
# ---------------------------------------------------------------------------

@require_auth("summarize")
async def summarize(input: SummarizeInput) -> SummarizeOutput:
    """Summarize text or a document using the existing generation path (disabled by default)."""
    _require_write_tools_enabled("summarize")
    audit_event("summarize", "start", has_text=bool(input.text), doc_id=input.doc_id, max_length=input.max_length)

    # Resolve the text to summarize
    if input.text:
        text_to_summarize = input.text
    elif input.doc_id:
        store = _get_store()
        text_to_summarize = ""
        for record in store.records:
            if str(record.get("id", "")) == input.doc_id:
                text_to_summarize = str(record.get("text", ""))
                break
        if not text_to_summarize:
            audit_event("summarize", "not_found", doc_id=input.doc_id)
            raise McpToolError("doc_not_found", "Document not found", details={"doc_id": input.doc_id})
    else:
        raise McpToolError("invalid_input", "Either text or doc_id must be provided")

    # Truncate to a manageable size for the LLM context window
    if len(text_to_summarize) > SUMMARIZE_MAX_CONTEXT_CHARS:
        text_to_summarize = text_to_summarize[:SUMMARIZE_MAX_CONTEXT_CHARS]

    # Wrap the text as a RetrievedContext so the existing generation path handles it
    context = RetrievedContext(
        citation_id=1,
        document_id=input.doc_id or "inline-text",
        chunk_id="chunk-0",
        text=text_to_summarize,
        metadata={"source": "summarize"},
    )

    try:
        ollama = _get_ollama()
        answer = ollama.generate(
            f"Summarize the following text in approximately {input.max_length} words.",
            [context],
        )
    except McpToolError:
        raise
    except Exception as exc:  # noqa: BLE001
        audit_event("summarize", "error", error_type=type(exc).__name__)
        raise McpToolError("summarize_failed", "Summarization failed") from exc

    audit_event("summarize", "ok", summary_chars=len(answer.answer))
    return SummarizeOutput(summary=answer.answer)
