# Implementation Plan: Observability and MCP

## Status and scope

- Observability: **partially complete**. Metadata-only spans are instrumented in the local RAG answer path; Langfuse Cloud OTLP configuration is documented; token/cost/latency tracking is integrated; unit tests cover no-raw-content behavior. Not verified in this repo: end-to-end exporter evidence, request-boundary ID, generic redaction helper, MCP spans, sanitized walkthrough, and controlled failure/retry test.
- MCP server: **partially complete**. FastMCP server exists with read tools plus write-capable `ingest_url`/`summarize`; it is not the first-release read-only server described below.
- Repository: `ragAgent`
- Intended order: stabilize evaluation identifiers and data-handling rules, implement tracing, then expose the existing knowledge base through MCP.
- These phases add operational visibility and a tool interface; they do not replace the current RAG pipeline or retrieval/evaluation plans.

The project roadmap's bounded, read-only MCP scope remains the intended first-release security boundary. The current code includes URL ingestion and other write-capable tools, so those tools must be treated as unsafe or disabled until the mitigations below are implemented and tested. Retrieval tuning and reranking remain a separate decision based on evaluation results.

## Goals

### Observability

Make a request diagnosable end to end: which stages ran, which sources were used, where time or errors occurred, whether retries happened, and what model/token/cost metadata is available. Link traces to evaluation runs and cases without using reference answers as runtime inputs.

### Knowledge-base MCP server

Provide a standard, read-only interface to the existing retrieval and document data. A client must be able to search, inspect a returned document, and discover available collections while preserving source identifiers and enforcing bounded, validated calls.

## Non-goals

- Changing retrieval ranking, chunking, prompts, model providers, or answer quality behavior.
- Enabling ingestion, URL fetching, document mutation, arbitrary filesystem access, or general-purpose tools.
- Building a second retrieval/indexing implementation for MCP.
- Requiring a hosted observability service for normal application startup, tests, or local development.
- Treating traces or MCP protocol conformance as proof that the application is secure.

## Observability and tracing

### Current implementation status

- `src/tracing/` provides opt-in OpenTelemetry setup. Tracing stays disabled unless `RAG_TRACING_ENABLED=true` and an OTLP traces endpoint is configured. `.env` is auto-loaded via python-dotenv.
- `src/generation/local_rag.py` records root, dense retrieval, BM25, RRF, optional cross-encoder, context preparation, and generation spans. `run_id` and `case_id` can be attached for evaluation trace linking. Attributes include durations, model/config names, counts, citation-validation counts, and source IDs; it does not attach question, prompt, answer, or document text.
- `src/generation/ollama.py` uses `traced_llm_call` from `tracing_metrics.py` for the LLM generation span, recording provider, model, prompt/completion tokens, cost, and latency. Raw question and answer text are NOT recorded as span attributes (data protection).
- `src/generation/tracing_metrics.py` provides `traced_llm_call` context manager for token/cost/latency tracking and `estimate_cost_usd()` helper.
- New evaluation reports receive a UUID `run_id` and UTC start time. Case IDs remain available in the report for later trace correlation; `run_id`/`case_id` can be passed to `answer_question()` and are set as span attributes.
- Install the `tracing` extra and configure `RAG_TRACING_ENABLED`, `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` (full traces URL), and `OTEL_EXPORTER_OTLP_HEADERS` to export spans. Langfuse Cloud keys (`LANGFUSE_PUBLIC_KEY`/`LANGFUSE_SECRET_KEY`) are also supported and auto-configure the endpoint and Basic auth. Without configuration, answer generation proceeds without tracing.
- Tests in `tests/unit/test_tracing.py` verify: tracing disabled/enabled does not change RAG results, no sensitive data in span attributes, flush runs without error, and LANGFUSE key auto-configuration.

### Implementation status summary

Phase 6 observability is partially complete. Opt-in spans are implemented for `rag.answer`, `rag.retrieval.dense`, `rag.retrieval.bm25`, `rag.retrieval.rrf_fusion`, optional `rag.retrieval.cross_encoder`, `rag.context.prepare`, `rag.generation`, and `rag.llm.generate`. Langfuse Cloud OTLP configuration is supported by code and unit tests. This repository does not contain an exported trace or Langfuse UI evidence artifact, so end-to-end export validation is not independently verifiable here.

Remaining items before marking Phase 6 complete:
- Request-boundary/request ID in addition to evaluation run/case IDs
- Generic redaction helper and documented data-retention policy
- MCP tool-call spans and tool-to-RAG trace linkage
- Controlled failure injection test (timeout/retry visible in traces)
- Sanitized trace walkthrough with saved evidence

### Proposed design

Use OpenTelemetry-compatible spans at the application boundaries and Langfuse as the initial trace viewer/export target. Keep the tracing adapter behind `src/tracing/` so application code does not depend on a vendor-specific API. If the selected Langfuse integration cannot consume the chosen OTel instrumentation without duplicating spans, record that as a short implementation decision before adding an alternative exporter.

Tracing must be optional: when tracing is disabled, or an exporter is unavailable, normal RAG behavior and deterministic tests continue to work. Export failures should be surfaced through the repository's normal logging, but must not turn a successful answer into a failed request.

### Span and metadata coverage

Instrument these boundaries as they exist in the current pipeline:

1. Request/answer operation root.
2. Dense retrieval, BM25 retrieval, and RRF fusion.
3. Context expansion/selection.
4. Model generation, including provider/model and retry/timeout outcome.
5. Citation validation and final response.
6. MCP tool calls when the MCP server is added.

Use a trace ID for each operation and a request ID where an external request boundary exists. When running evaluations, attach run ID and case ID as attributes. Do not invent evaluation IDs for ordinary requests.

Record only fields needed for diagnosis, such as stage duration, outcome/error category, candidate and selected counts, source document/chunk IDs, context size, retry count, model name, and provider-reported input/output tokens. Record cost only when directly provided or calculated from a versioned rate card; label estimates and record the rate-card version. Do not infer or present unavailable token/cost data as measured.

### Data protection

- Default to metadata-only traces; do not export raw question, prompt, answer, or document text.
- Never record credentials, authorization headers, secrets, or full environment/config values.
- If content capture is later needed for controlled debugging, require an explicit opt-in, define redaction and retention behavior, and document the data scope before enabling it.
- Include source identifiers rather than source text so an authorized operator can locate evidence in the existing store.
- Use synthetic/fixture content for trace screenshots and demonstrations.

### Implementation sequence

1. Confirm evaluation run/case ID fields and document the trace data policy.
2. Define stable span names and typed/helper APIs in `src/tracing/`; make the no-op/disabled path explicit.
3. Instrument retrieval, fusion, context selection, generation, and citation validation without changing their outputs.
4. Add OTel/Langfuse configuration using environment variables; update `.env.example` with names and safe placeholders only.
5. Provide an opt-in local trace-viewer setup if it is useful for the project; do not make Docker a prerequisite for the application.
6. Run a small, fixed, sanitized replay set and verify end-to-end span parentage, source identifiers, latency, errors, retries, and token/cost availability.
7. Inject one controlled failure (for example a fixture timeout or retry) and record a concise incident review: signal, root cause, correction, and verification.

### Observability acceptance criteria

| Criterion | Status |
|-----------|--------|
| A single trace/request ID links all executed RAG stages; evaluation runs additionally retain their run/case IDs. | Partial: eval run/case IDs exist; no request-boundary ID |
| Retrieval, context, generation, and citation-validation spans show status and duration, with source IDs and counts where applicable. | Done |
| Provider-reported tokens and defensibly calculated cost appear when available; missing values remain explicitly unavailable. | Done |
| A controlled timeout/retry is visible and attributable to the correct stage. | Optional (not yet implemented) |
| Automated tests prove tracing disabled/enabled does not change the RAG result; exporter failures are surfaced through logging without changing the application result. | Partial: no-op behavior tested; no exporter-failure test |
| A trace review confirms no secrets or raw user/document content are exported by default. | Done |
| A short walkthrough can identify the slow or failed stage, selected evidence identifiers, retries, and available token/cost data from a trace. | Optional (not yet documented) |

## Read-only knowledge-base MCP server

### Initial tool surface

Intended first release (read-only). Current code also registers write-capable tools that are outside this boundary:

| Tool | Purpose | Required behavior |
|---|---|---|
| `search_docs` | Search the configured knowledge base using the existing retrieval path | Validate query and limits; return ranked results with stable document/chunk IDs, scores where meaningful, and citation/source metadata. |
| `get_doc` | Retrieve an authorized document or chunk by stable ID | Return only the requested stored content and metadata; reject unknown or malformed IDs with a structured error. |
| `list_collections` | Discover configured collections | Return an allowlisted collection name and safe summary metadata; do not expose filesystem paths or backend credentials. |

Use typed Pydantic input/output models and reuse existing application services. Define maximum query lengths, result counts, and response sizes. Keep errors structured and avoid returning stack traces, secrets, internal paths, or raw backend exceptions to clients.

### Transport, identity, and permissions

1. Build and test stdio transport first for local MCP clients.
2. Add Streamable HTTP only when a selected client or deployment requires it.
3. Treat stdio as a local process boundary; document its launch configuration and accessible data.
4. For HTTP, require an explicit authentication and authorization design before exposing the server. Do not assume that binding to localhost is sufficient protection.
5. Apply least privilege per tool. The initial server has read-only access to the configured collection; it must not expose index rebuilds, ingestion, shell, filesystem, or network-fetch capabilities.
6. Audit tool name, outcome, duration, and a request/correlation ID. Avoid logging full query or returned document text by default. Link calls to observability traces when tracing is enabled.

### Threats and mitigations

- **Prompt injection in retrieved content:** treat documents as untrusted data; return provenance and content as data, not instructions. The MCP server does not execute instructions found in documents.
- **Over-broad data access:** expose only configured collections and known document IDs; do not accept arbitrary paths or backend queries.
- **Resource exhaustion:** bound query size, result count, response size, and execution time; test invalid and excessive values.
- **Information leakage:** sanitize client-facing errors and audit logs; do not return internal paths, credentials, or stack traces.
- **Unauthorized HTTP access:** do not enable HTTP until authentication, tool-level authorization, and deployment exposure are configured and tested.
- **SSRF and unintended writes:** `ingest_url` and all URL fetching are excluded from this release.

### Implementation sequence

1. Identify and test the existing retrieval, document lookup, and collection-discovery interfaces; add only thin adapters where needed.
2. Keep the three read-only tools enabled by default; gate `ingest_url` and `summarize` behind an explicit unsafe/developer flag until their mitigations are implemented.
3. Implement stdio mode and an example client configuration that uses local environment-specific paths without committing secrets.
4. Add structured error codes, tool-level authorization hooks, access/audit logging, correlation IDs, bounded timeouts, and tracing/correlation integration.
5. Add fixture tests for normal results, no results, invalid IDs/arguments, limit enforcement, backend errors, denied access, SSRF attempts, redirect attempts, and oversized input.
6. Validate the server with MCP Inspector and one selected MCP client. Commit a screenshot/log/export as evidence and demonstrate a two-step `search_docs` → `get_doc` flow.
7. Keep Streamable HTTP bound to localhost unless a concrete client need exists; add authentication and authorization tests before exposing it beyond localhost.

### MCP acceptance criteria

- MCP Inspector and a selected client can call all three tools successfully over stdio. Setup instructions exist; no evidence artifact is committed.
- A search result can be followed by `get_doc` using returned provenance identifiers. Direct tool tests exist.
- Invalid, oversized, and unauthorized requests are rejected with structured errors and an auditable outcome. Not implemented: structured error codes and audit log.
- Tests establish that the server cannot ingest, mutate, access arbitrary paths, or fetch arbitrary URLs. Not implemented; write-capable tools are registered by default.
- Tool calls appear in traces when tracing is enabled and do not expose raw query/document contents by default. Not implemented.
- If Streamable HTTP is included, unauthenticated and insufficiently authorized requests are rejected; otherwise the plan and README explicitly state it is not exposed. Shared bearer token exists; no auth or authorization tests are committed.

## Order, dependencies, and decision gates

1. Stabilize evaluation run/case identifiers and the no-raw-content-by-default policy.
2. Implement core spans and validate a local trace end to end.
3. Implement the read-only stdio server on existing service interfaces.
4. Add MCP trace spans and validate tool-to-RAG trace linkage.
5. Decide separately whether write tools are needed; do not enable `ingest_url`/`summarize` solely to complete a checklist.
6. Decide separately whether HTTP transport is needed; do not add it solely to complete a checklist.

Observability can begin before all live evaluation runs are complete once the identifiers and privacy policy are stable. The MCP server depends on existing retrieval/document interfaces, not on reranking or a new API. Neither effort changes the retrieval and answer evaluation labels or acceptance results. Reranking remains conditional on evaluation failure analysis.

## Deliverables

- `src/tracing/` instrumentation/configuration and tests.
- `src/mcp_server/` (or an equivalent clearly isolated package) with the three read-only tools and tests.
- Safe `.env.example` entries and local client configuration instructions.
- A sanitized trace walkthrough and one controlled-failure review.
- MCP Inspector/client evidence and a concise threat-model section in the README.
- Updated `PROJECT_PLAN.md` status based on actual implementation and validation; do not mark a phase complete based on scaffolding alone.

## Current status notes (2026-12-14)

The items above are targets, not current achievements. Current gaps are tracked in `PROJECT_PLAN.md` and `README.md`: P1 regenerates answers from PR code with frozen contexts but still lacks retrieval regeneration, artifact upload, and human-adjudicated labels; P2 lacks request IDs, generic masking, MCP spans, exporter evidence, walkthrough, and controlled failure; P3 registers write tools without the stated read-only security boundary.
