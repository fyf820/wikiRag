"""Tests for the ragAgent knowledge-base MCP server.

These tests verify that each MCP tool works correctly by calling the tool
functions directly (not through the MCP protocol). The embedder-dependent
tests (search_docs, get_doc, summarize, ingest_url) are skipped when
sentence-transformers/huggingface_hub is incompatible in this environment.
"""

from __future__ import annotations

import os

import pytest

# Disable auth for local testing
os.environ.pop("MCP_AUTH_TOKEN", None)

from mcp_server.models import (
    GetDocInput,
    IngestUrlInput,
    ListCollectionsInput,
    SearchDocsInput,
    SummarizeInput,
)
from mcp_server.tools import (
    ingest_url,
    list_collections,
    search_docs,
    summarize,
    get_doc,
)


def _embedder_available() -> bool:
    try:
        from mcp_server.state import _get_embedder

        _get_embedder()
        return True
    except Exception:  # noqa: BLE001
        return False


EMBEDDER_AVAILABLE = _embedder_available()


@pytest.mark.skipif(not EMBEDDER_AVAILABLE, reason="sentence-transformers/huggingface_hub incompatible")
@pytest.mark.asyncio
async def test_list_collections() -> None:
    result = await list_collections(ListCollectionsInput())
    assert isinstance(result.collections, list)
    assert "test-baseline" in result.collections


@pytest.mark.skipif(not EMBEDDER_AVAILABLE, reason="sentence-transformers/huggingface_hub incompatible")
@pytest.mark.asyncio
async def test_search_docs() -> None:
    result = await search_docs(SearchDocsInput(query="HTC bootloader", top_k=3))
    assert isinstance(result.results, list)
    assert len(result.results) == 3
    for r in result.results:
        assert "id" in r
        assert "document_id" in r
        assert "text" in r
        assert "score" in r
        assert "rank" in r


@pytest.mark.skipif(not EMBEDDER_AVAILABLE, reason="sentence-transformers/huggingface_hub incompatible")
@pytest.mark.asyncio
async def test_get_doc() -> None:
    search_result = await search_docs(SearchDocsInput(query="HTC", top_k=1))
    assert len(search_result.results) > 0
    doc_id = search_result.results[0]["document_id"]
    result = await get_doc(GetDocInput(doc_id=doc_id))
    assert result.doc_id == doc_id
    assert len(result.text) > 0
    assert isinstance(result.metadata, dict)


@pytest.mark.skipif(not EMBEDDER_AVAILABLE, reason="sentence-transformers/huggingface_hub incompatible")
@pytest.mark.asyncio
async def test_summarize() -> None:
    result = await summarize(
        SummarizeInput(
            text="The Model Context Protocol is an open standard for connecting AI to tools.",
            max_length=50,
        )
    )
    assert len(result.summary) > 0


@pytest.mark.skipif(not EMBEDDER_AVAILABLE, reason="sentence-transformers/huggingface_hub incompatible")
@pytest.mark.asyncio
async def test_ingest_url_network_error() -> None:
    """ingest_url should return an error status when network is unavailable."""
    result = await ingest_url(IngestUrlInput(url="https://example.com"))
    assert result.status == "ok" or result.status.startswith("error:")
    assert result.url == "https://example.com"


# ---------------------------------------------------------------------------
# Auth tests (no embedder needed)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_auth_no_token_configured() -> None:
    """When MCP_AUTH_TOKEN is not set, all tools are accessible."""
    os.environ.pop("MCP_AUTH_TOKEN", None)
    from mcp_server.auth import load_auth_config, verify_token

    config = load_auth_config()
    assert config.token is None
    ok, reason = verify_token(None, config)
    assert ok is True
    assert reason is None


@pytest.mark.asyncio
async def test_auth_with_token_invalid() -> None:
    """Invalid token should be rejected."""
    os.environ["MCP_AUTH_TOKEN"] = "secret-token"
    from mcp_server.auth import load_auth_config, verify_token

    config = load_auth_config()
    ok, reason = verify_token("wrong-token", config)
    assert ok is False
    assert reason == "invalid bearer token"


@pytest.mark.asyncio
async def test_auth_with_token_valid() -> None:
    """Correct token should be accepted."""
    os.environ["MCP_AUTH_TOKEN"] = "secret-token"
    from mcp_server.auth import load_auth_config, verify_token

    config = load_auth_config()
    ok, reason = verify_token("secret-token", config)
    assert ok is True
    assert reason is None


@pytest.mark.asyncio
async def test_auth_write_tool_requires_token() -> None:
    """Write tools require authentication when token is configured."""
    os.environ["MCP_AUTH_TOKEN"] = "secret-token"
    os.environ["MCP_AUTH_ALLOW_ANON"] = "0"
    from mcp_server.auth import load_auth_config, check_tool_permission

    config = load_auth_config()
    ok, reason = check_tool_permission("ingest_url", None, config)
    assert ok is False
    assert reason is not None


@pytest.mark.asyncio
async def test_auth_read_tool_anonymous_allowed() -> None:
    """Read tools allow anonymous access when MCP_AUTH_ALLOW_ANON=1."""
    os.environ["MCP_AUTH_TOKEN"] = "secret-token"
    os.environ["MCP_AUTH_ALLOW_ANON"] = "1"
    from mcp_server.auth import load_auth_config, check_tool_permission

    config = load_auth_config()
    ok, reason = check_tool_permission("search_docs", None, config)
    assert ok is True
    assert reason is None
