"""Knowledge-base MCP server for ragAgent.

Exposes existing retrieval/document capabilities as MCP tools:
search_docs, get_doc, list_collections, ingest_url, summarize.

Modules:
    config   - paths and defaults
    models   - Pydantic input/output schemas
    state    - lazy initialization of shared resources
    tools    - tool implementations wrapping retrieval/ingestion/generation
    server   - FastMCP instance, tool registration, transports
"""

from .server import mcp, run_http, run_stdio

__all__ = ["mcp", "run_stdio", "run_http"]
__version__ = "0.1.0"
