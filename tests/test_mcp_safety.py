"""Lightweight MCP tool safety/behavior tests (no embedding model required)."""

from __future__ import annotations

import os
import socket

import pytest

os.environ.pop("MCP_AUTH_TOKEN", None)

from mcp_server.models import IngestUrlInput, ListCollectionsInput, SummarizeInput
from mcp_server.safety import McpToolError
from mcp_server.tools import ingest_url, list_collections, summarize


@pytest.mark.asyncio
async def test_list_collections_returns_names() -> None:
    result = await list_collections(ListCollectionsInput())
    assert isinstance(result.collections, list)
    assert "test-baseline" in result.collections


@pytest.mark.asyncio
async def test_summarize_disabled_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    from mcp_server import tools as tools_mod

    monkeypatch.setattr(tools_mod, "MCP_ENABLE_WRITE_TOOLS", False)
    with pytest.raises(McpToolError) as exc:
        await summarize(SummarizeInput(text="hello", max_length=50))
    assert exc.value.code == "write_tools_disabled"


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

    class FakeHeaders:
        def get(self, key):
            return "100" if key == "Content-Length" else None

        def get_content_charset(self):
            return "utf-8"

    class FakeResponse:
        status = 200
        headers = FakeHeaders()

        def getcode(self):
            return 200

        def read(self, n=-1):
            return b"<html>"

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    class FakeOpener:
        def open(self, request, timeout=0):  # noqa: ANN001
            return FakeResponse()

    monkeypatch.setattr(safety_mod.urllib.request, "build_opener", lambda *a, **k: FakeOpener())
    with pytest.raises(McpToolError) as exc:
        await ingest_url(IngestUrlInput(url="https://example.com"))
    assert exc.value.code == "content_too_large"


@pytest.mark.asyncio
async def test_ingest_url_rejects_bad_scheme(monkeypatch: pytest.MonkeyPatch) -> None:
    from mcp_server import tools as tools_mod

    monkeypatch.setattr(tools_mod, "MCP_ENABLE_WRITE_TOOLS", True)
    monkeypatch.setenv("MCP_INGEST_ALLOWLIST", "example.com")
    with pytest.raises(McpToolError) as exc:
        await ingest_url(IngestUrlInput(url="file:///etc/passwd"))
    assert exc.value.code == "invalid_url_scheme"
