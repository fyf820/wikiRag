# Phase 3 MCP Security Boundary — Threat Model & Verification Evidence

Date: 2026-12-15  
Repository: `ragAgent`  
Scope: `src/mcp_server/` (knowledge-base MCP server)  
Status: **partially complete / hardened default boundary**

## Security boundary

The first-release MCP boundary is intentionally read-only. By default the server
registers and exposes only:

- `search_docs`
- `get_doc`
- `list_collections`

Write-capable tools (`ingest_url`, `summarize`) are **not registered by default**
and also fail closed at the tool layer with structured error code
`write_tools_disabled`. They can only be enabled by explicitly setting:

```
MCP_ENABLE_WRITE_TOOLS=1
```

This opt-in is intended for a trusted local/developer environment only.

## Threats and mitigations

| Threat | Mitigation implemented here |
|---|---|
| Arbitrary URL fetching / SSRF via `ingest_url` | Default disabled; `http`/`https` only; `MCP_INGEST_ALLOWLIST` host allowlist (exact domain + subdomains); localhost, literal private/reserved IPs and DNS resolutions to private/reserved IPs blocked when `MCP_INGEST_BLOCK_PRIVATE_NETWORKS=1` (default). |
| Redirect-based allowlist bypass | Redirects are not followed automatically; each `Location` is revalidated with the same URL policy; max redirect count is bounded by `MCP_INGEST_MAX_REDIRECTS` (default 3). |
| Resource exhaustion | `MCP_INGEST_MAX_BYTES` (default 1,000,000), `MCP_INGEST_TIMEOUT_SECONDS` (default 15), `top_k` bounded to 1–50, `summarize` context capped by `SUMMARIZE_MAX_CONTEXT_CHARS`. |
| Unstructured or leaky errors | `McpToolError` carries stable `code` + safe `message` + optional safe `details`; no stack traces or internal paths are returned by tool code. |
| Missing audit trail | `audit_event()` emits JSON lines with UTC timestamp, tool name, outcome, and safe fields only; full query, full document text, URLs with credentials/secrets are not logged. |
| Prompt injection in retrieved content | Documents are returned as data with provenance IDs; MCP tools do not execute instructions found in documents. This remains an input-trust constraint for clients. |
| Unauthenticated HTTP exposure | Shared bearer token + tool-level permissions remain; HTTP transport is still only intended for localhost unless a full auth design is added. |

## Structured error codes

Observed tool error codes include:

- `write_tools_disabled`
- `url_not_allowlisted`, `invalid_url_scheme`, `invalid_url_host`, `invalid_url_credentials`
- `blocked_private_network`, `dns_resolution_failed`
- `fetch_timeout`, `fetch_network_error`, `fetch_http_error`, `content_too_large`, `too_many_redirects`
- `doc_not_found`, `search_failed`, `get_doc_failed`, `list_collections_failed`, `summarize_failed`

`McpToolError.to_dict()` can be used by transports/clients that support structured tool errors.

## Verification evidence

### 1) MCP protocol / read-only default surface

Command (Windows, from repository root):

```powershell
$env:PYTHONPATH="src"
python tests/test_mcp_protocol.py
```

Observed output during verification:

```text
Server: rag-agent-knowledge-base v4.2.7
Protocol: 2025-11-25
Found 3 tools: ['search_docs', 'get_doc', 'list_collections']
MCP PROTOCOL CONNECTION VERIFIED SUCCESSFULLY
```

This verifies that the MCP stdio handshake succeeds and that write-capable
tools are absent by default.

### 2) Safety tests

```powershell
python -m pytest tests/test_mcp_safety.py tests/test_mcp_server.py -q
```

Observed: `15 passed, 5 skipped` (skipped tests require the embedding model).

Covered cases:

- write tools disabled by default (`summarize`, `ingest_url`)
- host allowlist rejection
- private-network DNS resolution blocking
- response size limit enforcement
- invalid URL scheme rejection
- auth token/permission checks

### 3) Audit log example

`audit_event()` logs JSON lines at `INFO` level under logger `rag_agent.mcp`.
Example shape (no raw question/document text):

```json
{"event":"mcp_tool_audit","outcome":"blocked","tool":"ingest_url","url":"https://evil.example.org/page","code":"url_not_allowlisted","ts":"2026-12-15T..."}
```

## Remaining gaps

- MCP tool-call spans and tool-to-RAG trace linkage are not implemented yet.
- These controls do not make arbitrary URL ingestion safe in production; `ingest_url` remains an opt-in developer tool and needs a full threat-model review, content scanning, and deployment-specific policy before any broader use.
- Streamable HTTP remains localhost-oriented; do not expose it beyond localhost without an explicit authn/authz and network-exposure design.
