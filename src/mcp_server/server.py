"""FastMCP server entry point.

Creates the MCP server instance, registers all tools, and provides
transport entry points (stdio and Streamable HTTP).

Edit `src/mcp_server/tools.py` to change tool logic.
Edit `src/mcp_server/models.py` to change tool input/output schemas.
Edit `src/mcp_server/config.py` to change paths and defaults.
Edit `src/mcp_server/auth.py` to change auth rules.
"""

from __future__ import annotations

import argparse
import os

from fastmcp import FastMCP

from .auth import load_auth_config, set_current_token
from .config import MCP_ENABLE_WRITE_TOOLS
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
from .tools import (
    get_doc,
    ingest_url,
    list_collections,
    search_docs,
    summarize,
)

mcp = FastMCP("rag-agent-knowledge-base")

# Register tools. Each function is plain async logic (defined in tools.py)
# and wired here to the MCP protocol. Auth wrappers (@require_auth) are
# already applied in tools.py.
mcp.tool(search_docs)
mcp.tool(get_doc)
mcp.tool(list_collections)
if MCP_ENABLE_WRITE_TOOLS:
    mcp.tool(ingest_url)
    mcp.tool(summarize)


def run_stdio(token: str | None = None) -> None:
    """Run the MCP server over stdio (for Claude Desktop / Cursor).

    Args:
        token: Bearer token required for all clients. If None, reads from
            MCP_AUTH_TOKEN env var. If no token is configured, auth is
            disabled (all clients allowed).
    """
    if token is None:
        token = os.getenv("MCP_AUTH_TOKEN")
    set_current_token(token)
    mcp.run()


def run_http(host: str = "127.0.0.1", port: int = 8000, token: str | None = None) -> None:
    """Run the MCP server over Streamable HTTP.

    Args:
        host: Bind address.
        port: Bind port.
        token: Bearer token required for all clients. If None, reads from
            MCP_AUTH_TOKEN env var.
    """
    if token is None:
        token = os.getenv("MCP_AUTH_TOKEN")
    set_current_token(token)
    mcp.run(transport="streamable-http", host=host, port=port)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the ragAgent knowledge-base MCP server")
    parser.add_argument(
        "--transport",
        choices=["stdio", "http"],
        default="stdio",
        help="Transport to use (default: stdio)",
    )
    parser.add_argument("--host", default="127.0.0.1", help="HTTP bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="HTTP bind port (default: 8000)")
    parser.add_argument(
        "--token",
        default=None,
        help="Bearer token for MCP auth (default: MCP_AUTH_TOKEN env var)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.transport == "http":
        run_http(host=args.host, port=args.port, token=args.token)
    else:
        run_stdio(token=args.token)


if __name__ == "__main__":
    main()
