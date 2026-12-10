"""Minimal MCP client test — verifies server connection and tool listing.

This tests the exact protocol layer OpenCode uses to connect to the server.
Does not call tools that need external services (Ollama, network).
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

# Add src to path so we can import directly too
sys.path.insert(0, str(Path(r"C:\Users\fyf08\OneDrive\Desktop\CODE\ragAgent/src")))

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
            print(f"Server: {result.server_info.name} v{result.server_info.version}")
            print(f"Protocol: {result.protocol_version}")
            print(f"Tools capability: {result.capabilities.tools}")
            print()

            # List tools (this is what OpenCode does to discover available tools)
            print("Listing available tools...")
            tools_result = await session.list_tools()
            tool_names = [t.name for t in tools_result.tools]
            print(f"Found {len(tool_names)} tools: {tool_names}")
            print()

            # Show tool schemas (what OpenCode reads to know how to call each tool)
            for tool in tools_result.tools:
                print(f"Tool: {tool.name}")
                print(f"  Description: {tool.description}")
                print(f"  Input schema: {tool.input_schema}")
                print()

            print("MCP PROTOCOL CONNECTION VERIFIED SUCCESSFULLY")
            print("OpenCode can connect to and use this MCP server.")


if __name__ == "__main__":
    asyncio.run(main())
