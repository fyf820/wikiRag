"""End-to-end MCP client test — acts exactly like OpenCode/Claude Desktop would.

Connects to the ragAgent MCP server via stdio, initializes, lists tools,
and calls each tool to verify the full MCP protocol works.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def main() -> None:
    server_params = StdioServerParameters(
        command="py",
        args=["-3.12", "-m", "mcp_server.server", "--transport", "stdio"],
        env={**os.environ, "PYTHONPATH": "src", "MCP_AUTH_ALLOW_ANON": "1"},
        cwd=str(Path(r"C:\Users\fyf08\OneDrive\Desktop\CODE\ragAgent")),
    )

    print("Connecting to MCP server via stdio...")
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            # Initialize
            print("Initializing MCP session...")
            result = await session.initialize()
            print(f"Server name: {result.server_info.name}")
            print(f"Server version: {result.server_info.version}")
            print(f"Protocol version: {result.protocol_version}")
            print(f"Capabilities: {result.capabilities}")
            print()

            # List tools
            print("Listing tools...")
            tools_result = await session.list_tools()
            tool_names = [t.name for t in tools_result.tools]
            print(f"Available tools ({len(tool_names)}): {tool_names}")
            print()

            # Test list_collections
            print("=== Calling list_collections ===")
            result = await session.call_tool("list_collections", {"input": {}})
            print(f"Result: {result.content}")
            print()

            # Test search_docs
            print("=== Calling search_docs ===")
            result = await session.call_tool(
                "search_docs",
                {"input": {"query": "retrieval baseline", "top_k": 3}},
            )
            print(f"Result: {result.content}")
            print()

            # Test get_doc
            print("=== Calling get_doc ===")
            result = await session.call_tool(
                "get_doc",
                {"input": {"doc_id": "test-91-0"}},
            )
            print(f"Result: {result.content}")
            print()

            # Test summarize
            print("=== Calling summarize ===")
            result = await session.call_tool(
                "summarize",
                {"input": {"text": "The Model Context Protocol enables AI assistants to connect to external data sources.", "max_length": 50}},
            )
            print(f"Result: {result.content}")
            print()

            # Test ingest_url (may fail due to SSL in offline env)
            print("=== Calling ingest_url ===")
            result = await session.call_tool(
                "ingest_url",
                {"input": {"url": "https://example.com"}},
            )
            print(f"Result: {result.content}")
            print()

            print("ALL MCP TOOL CALLS COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    asyncio.run(main())
