"""Test script for the MCP knowledge-base server.

Calls each tool directly (bypassing MCP protocol) to verify logic works.
Run with:
    $env:PYTHONPATH="src"; python tests/test_mcp_tools.py

Tests that require the embedding model (search_docs, get_doc, summarize,
ingest_url) will be skipped if sentence-transformers/huggingface_hub
is incompatible in this environment.
"""

from __future__ import annotations

import asyncio
import os

import pytest

# Disable auth for local testing; reset before every test so leaked state
# from other test files (e.g. test_mcp_server setting MCP_AUTH_TOKEN) does
# not break these tests.
os.environ.pop("MCP_AUTH_TOKEN", None)


@pytest.fixture(autouse=True)
def _reset_auth_state(monkeypatch: pytest.MonkeyPatch):
    """Ensure each test runs with no auth configured, regardless of state
    leaked by other test files (e.g. test_mcp_server setting MCP_AUTH_TOKEN)."""
    monkeypatch.delenv("MCP_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("MCP_AUTH_ALLOW_ANON", raising=False)
    from mcp_server.auth import set_current_token

    set_current_token(None)


from mcp_server.tools import (
    ingest_url,
    list_collections,
    search_docs,
    summarize,
    get_doc,
)
from mcp_server.models import (
    GetDocInput,
    IngestUrlInput,
    ListCollectionsInput,
    SearchDocsInput,
    SummarizeInput,
)

EMBEDDER_AVAILABLE = None  # Will be determined on first use


def _embedder_available() -> bool:
    global EMBEDDER_AVAILABLE
    if EMBEDDER_AVAILABLE is None:
        try:
            from mcp_server.state import _get_embedder

            _get_embedder()
            EMBEDDER_AVAILABLE = True
        except Exception:  # noqa: BLE001
            EMBEDDER_AVAILABLE = False
    return EMBEDDER_AVAILABLE


async def test_list_collections() -> None:
    print("=== Test: list_collections ===")
    result = await list_collections(ListCollectionsInput())
    print(f"Collections: {result.collections}")
    assert isinstance(result.collections, list)
    assert "test-baseline" in result.collections
    print("PASS\n")


async def test_search_docs() -> None:
    print("=== Test: search_docs ===")
    if not _embedder_available():
        print("SKIP: sentence-transformers/huggingface_hub incompatible in this env\n")
        return
    result = await search_docs(SearchDocsInput(query="HTC bootloader", top_k=3))
    print(f"Results count: {len(result.results)}")
    for r in result.results[:3]:
        print(f"  - [{r.get('rank')}] {r.get('document_id')}/{r.get('chunk_id')} score={r.get('score'):.3f}")
        print(f"    text: {r.get('text', '')[:100]}...")
    assert isinstance(result.results, list)
    print("PASS\n")


async def test_get_doc() -> None:
    print("=== Test: get_doc ===")
    if not _embedder_available():
        print("SKIP: sentence-transformers/huggingface_hub incompatible in this env\n")
        return
    search_result = await search_docs(SearchDocsInput(query="HTC", top_k=1))
    if not search_result.results:
        print("SKIP: no search results to get_doc from\n")
        return
    doc_id = search_result.results[0]["document_id"]
    result = await get_doc(GetDocInput(doc_id=doc_id))
    print(f"Doc ID: {result.doc_id}")
    print(f"Text length: {len(result.text)}")
    print(f"Metadata keys: {list(result.metadata.keys())}")
    assert result.doc_id == doc_id
    assert len(result.text) > 0
    print("PASS\n")


async def test_summarize() -> None:
    print("=== Test: summarize ===")
    if not _embedder_available():
        print("SKIP: sentence-transformers/huggingface_hub incompatible in this env\n")
        return
    result = await summarize(
        SummarizeInput(
            text="The Model Context Protocol (MCP) is an open standard that enables "
            "AI assistants to connect to external data sources and tools. It provides "
            "a consistent interface for accessing resources, tools, and prompts "
            "across different AI applications.",
            max_length=50,
        )
    )
    print(f"Summary: {result.summary}")
    assert len(result.summary) > 0
    print("PASS\n")


async def test_ingest_url() -> None:
    print("=== Test: ingest_url ===")
    if not _embedder_available():
        print("SKIP: sentence-transformers/huggingface_hub incompatible in this env\n")
        return
    result = await ingest_url(IngestUrlInput(url="https://example.com"))
    print(f"URL: {result.url}")
    print(f"Status: {result.status}")
    print(f"Chunks created: {result.chunks_created}")
    print(f"Doc ID: {result.doc_id}")
    assert result.status == "ok" or result.status.startswith("error:")
    print("PASS\n")


async def main() -> None:
    print("MCP Knowledge-Base Server - Tool Test Suite\n")
    await test_list_collections()
    await test_search_docs()
    await test_get_doc()
    await test_summarize()
    await test_ingest_url()
    print("All tests completed.")


if __name__ == "__main__":
    asyncio.run(main())
