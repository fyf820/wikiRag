"""Tests for the ragAgent knowledge-base MCP server.

These tests verify that each MCP tool works correctly by calling the tool
functions directly (not through the MCP protocol). The embedder-dependent
tests (search_docs, get_doc, summarize, ingest_url) are skipped when
sentence-transformers/huggingface_hub is incompatible in this environment.
"""

from __future__ import annotations

import io
import os
import socket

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
from mcp_server.safety import McpToolError
from mcp_server.tools import (
    get_doc,
    ingest_url,
    list_collections,
    search_docs,
    summarize,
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
async def test_summarize_requires_explicit_enable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MCP_ENABLE_WRITE_TOOLS", "0")
    # reload config-driven guard by patching module constant
    from mcp_server import tools as tools_mod

    monkeypatch.setattr(tools_mod, "MCP_ENABLE_WRITE_TOOLS", False)
    with pytest.raises(McpToolError) as exc:
        await summarize(
            SummarizeInput(
                text="The Model Context Protocol is an open standard for connecting AI to tools.",
                max_length=50,
            )
        )
    assert exc.value.code == "write_tools_disabled"


@pytest.mark.skipif(not EMBEDDER_AVAILABLE, reason="sentence-transformers/huggingface_hub incompatible")
@pytest.mark.asyncio
async def test_ingest_url_disabled_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    from mcp_server import tools as tools_mod

    monkeypatch.setattr(tools_mod, "MCP_ENABLE_WRITE_TOOLS", False)
    with pytest.raises(McpToolError) as exc:
        await ingest_url(IngestUrlInput(url="https://example.com"))
    assert exc.value.code == "write_tools_disabled"


@pytest.mark.asyncio
async def test_ingest_url_rejects_non_allowlisted_host(monkeypatch: pytest.MonkeyPatch) -> None:
    from mcp_server import tools as tools_mod

    monkeypatch.setattr(tools_mod, "MCP_ENABLE_WRITE_TOOLS", True)
    monkeypatch.setenv("MCP_INGEST_ALLOWLIST", "docs.example.com")
    with pytest.raises(McpToolError) as exc:
        await ingest_url(IngestUrlInput(url="https://evil.example.org/page"))
    assert exc.value.code == "url_not_allowlisted"


@pytest.mark.asyncio
async def test_ingest_url_blocks_private_network_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    from mcp_server import safety as safety_mod
    from mcp_server import tools as tools_mod

    monkeypatch.setattr(tools_mod, "MCP_ENABLE_WRITE_TOOLS", True)
    monkeypatch.setenv("MCP_INGEST_ALLOWLIST", "example.com")
    monkeypatch.setenv("MCP_INGEST_BLOCK_PRIVATE_NETWORKS", "1")

    def fake_getaddrinfo(host, port, type=socket.SOCK_STREAM):  # noqa: A002, ANN001
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", port))]

    monkeypatch.setattr(safety_mod.socket, "getaddrinfo", fake_getaddrinfo)
    with pytest.raises(McpToolError) as exc:
        await ingest_url(IngestUrlInput(url="https://example.com"))
    assert exc.value.code == "blocked_private_network"


@pytest.mark.asyncio
async def test_ingest_url_enforces_max_size(monkeypatch: pytest.MonkeyPatch) -> None:
    from mcp_server import safety as safety_mod
    from mcp_server import tools as tools_mod

    monkeypatch.setattr(tools_mod, "MCP_ENABLE_WRITE_TOOLS", True)
    monkeypatch.setenv("MCP_INGEST_ALLOWLIST", "example.com")
    monkeypatch.setenv("MCP_INGEST_BLOCK_PRIVATE_NETWORKS", "0")
    monkeypatch.setenv("MCP_INGEST_MAX_BYTES", "32")

    class FakeResponse:
        status = 200
        headers = {"Content-Length": "100"}

        def getcode(self):
            return 200

        def read(self, n=-1):
            return b"<html>" + b"a" * 200

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    class FakeOpener:
        def open(self, request, timeout=0):  # noqa: ANN001
            return FakeResponse()

    monkeypatch.setattr(safety_mod, "_NoRedirect", object)
    monkeypatch.setattr(safety_mod.urllib.request, "build_opener", lambda *a, **k: FakeOpener())
    with pytest.raises(McpToolError) as exc:
        await ingest_url(IngestUrlInput(url="https://example.com"))
    assert exc.value.code == "content_too_large"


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
