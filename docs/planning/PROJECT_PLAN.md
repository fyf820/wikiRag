# RAG Agent Project Plan

## Goal

Build a modular retrieval-augmented generation agent for the `neural-bridge/rag-dataset-12000` dataset, with retrieval and answer quality evaluation included from the beginning.

For a review-friendly summary of Phase 5 results, decisions, caveats, and resume-ready wording, see [PHASE5_SUMMARY.md](./PHASE5_SUMMARY.md).

## Implementation phases

1. Dataset preparation — complete
2. Baseline chunking — complete
3. Retrieval baseline — complete
4. Answer generation with citations — complete
5. Retrieval and answer evaluation — historical retrieval and staged answer comparisons are complete; the active P1 artifact gate uses a fixed 50-case golden set and is **partially complete**. `eval-gate.yml` runs on PR/push, but it scores frozen answers/contexts rather than regenerating answers from PR code; `evals/` is gitignored, so a clean checkout lacks the frozen artifacts.
6. Observability, tracing, and agent evaluation — **partially complete**. Opt-in OpenTelemetry spans exist in the local RAG path with safe operational metadata and token/cost/latency fields; Langfuse Cloud OTLP configuration is documented and tests cover setup, but there is no exported trace artifact in this repo, no request-boundary ID, no generic redaction helper, and no controlled failure test. src/guardrails/ and src/agent_eval/ provide prompt-injection/OWASP patterns and promptfoo/garak formatting helpers; they are not an executed red-team program and are not wired into the main RAG path.
7. Knowledge-base MCP server — **partially complete**. FastMCP server exposes search_docs, get_doc, list_collections plus write-capable ingest_url and summarize; Pydantic schemas, stdio and Streamable HTTP transports, and a single shared bearer token with tool-level permissions exist. It is not a first-release read-only server: ingest_url fetches URLs and writes to the index without a domain allowlist or documented threat model. No audit log, structured error codes, correlation IDs, MCP trace spans, or repository Inspector evidence artifact are present. Aligns with PDF P3 at the tool-interface level only. Wraps existing retrieval/document/generation interfaces; no duplicate RAG backend.
8. Optional retrieval tuning and reranking — implemented and measured; cross-encoder stays opt-in. Conditional on the evaluation failure analysis and answer-quality evidence.
9. Further agent features and production hardening — deferred

See [OBSERVABILITY_AND_MCP_IMPLEMENTATION_PLAN.md](./OBSERVABILITY_AND_MCP_IMPLEMENTATION_PLAN.md) for the observability and MCP design, sequence, and acceptance criteria. These phases extend `ragAgent`; they do not introduce a second RAG backend.

## Retrieval baseline status

See [CHUNKING_PLAN.md](./CHUNKING_PLAN.md) for the 800-character, 100-character-overlap baseline and [RETRIEVAL_PLAN.md](./RETRIEVAL_PLAN.md) for the completed retrieval work.

The baseline configuration is fixed for the current MVP:

- Embedding model: `sentence-transformers/all-MiniLM-L6-v2`
- Chunks: 800 characters with 100-character overlap
- Chunk search: cosine similarity
- Lexical search: BM25
- Fusion: Reciprocal Rank Fusion (RRF), constant 60
- Candidate retrieval: 50 chunks from dense and 50 chunks from BM25
- Final output: top 10 unique documents
- Evaluation: full 2,399-question test split

### Full-test retrieval results

| Method | Recall@5 | Recall@10 | MRR | nDCG@10 | Failures |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense | 92.21% | 93.58% | 0.892574 | 0.903161 | 154 |
| BM25 | 95.12% | 96.17% | 0.928563 | 0.936671 | 92 |
| Hybrid RRF | 96.00% | 97.25% | 0.934974 | 0.944079 | 66 |

The current hybrid result is the selected MVP retrieval configuration. It solved 94 dense misses and introduced 6 compared with dense retrieval. Its failure analysis found 22 failures with relevant evidence in the hybrid top 50 and 44 without it in top 50. These remaining cases are not sufficient evidence for immediate reranking or chunk-size changes.

Weighted BM25/dense fusion and chunk-size comparisons are deferred. They should be reconsidered only if answer-generation evaluation shows retrieval evidence is still a bottleneck.

## Current work: Phase 5 P1 evaluation release gate

Phase 5 now includes the P1 Eval Gate deliverable: a reproducible, resource-capped answer-quality regression gate. The active set is exactly 50 frozen cases, not 80-120 and not 100/500. The previous 100-case JSONL is retained at `evals/golden_set-100-v1-archive.jsonl` for reproducing historical analyses only.

Estimated effort follows the supplied guidance: about three working days at low-to-moderate implementation complexity, excluding CI queue time and model downloads. The dataset is capped at 50 cases by user choice to reduce resource use.

### Current implementation

- `evals/golden_set.jsonl` contains the fixed seeded 50-case sample in RAGAS-compatible `question`, `ground_truth`, and `contexts` form, plus IDs/provenance. It is balanced 25/25 between `smoke-v1` and `representative-500-v1`.
- `evals/candidate_answers.jsonl` contains 50 baseline answers matching that exact set. The previous 86-answer artifact is retained as `evals/candidate_answers-86-v1-archive.jsonl`.
- `evals/run_quality_eval.py` supports RAGAS faithfulness, answer relevancy, context precision, and context recall, plus DeepEval GEval citation support and answer completeness. The current evaluated run used only three metrics to limit local work; all six remain in the gate configuration.
- `evals/test_rag_quality.py` compares the frozen report with baseline-relative regression thresholds in `baseline_scores.json`; there are no absolute 0.70 floors. It requires at least 10 cases, warns and exits green for 10-49 cases, and CI passes `--min-cases 50` with one worker.
- The 50-case answer comparison is recorded in `evals/quality_results-ollama-quality-sample-50-v1.json` and `evals/quality_results-ollama-quality-sample-50-v2-context-reviewed.json`. Current means are faithfulness 0.604, answer relevancy 0.728, and answer completeness 0.202 after a context-reviewed development iteration. The revision is not blind because dataset references were visible; do not treat it as an independent benchmark or as proof of general improvement.
- The retrieval baseline remains hybrid RRF; cross-encoder reranking remains opt-in. Earlier 100/370-case answer-stage work and 500-case retrieval experiments are historical artifacts; they are not the active answer-quality scope and no larger answer run is planned here.

### P1 target and remaining work

The target follows the supplied P1 guidance, capped to 50 cases for this laptop-constrained project:

1. Keep the fixed, versioned `evals/golden_set.jsonl` at 50 cases and document its provenance, limitations, and reviewed status.
2. Run all four RAGAS metrics (faithfulness, answer relevancy, context precision, context recall) and 2-3 task-specific DeepEval GEval metrics on those cases. Preserve per-case results and failure examples, not only means.
3. Calibrate provisional baseline-relative thresholds against a small human-reviewed subset; do not treat them as production quality bars until that review is recorded.
4. Keep `evals/test_rag_quality.py` as the stable artifact regression assertion for the full 50 cases (CI passes `--min-cases 50`).
5. Upgrade `.github/workflows/eval-gate.yml` from an artifact gate to a true PR blocker that regenerates answers from the PR's prompt/retrieval/generation code against the frozen 50 cases, uploads the report, and fails below the approved baseline. The current workflow evaluates frozen answers and does not exercise PR prompt/retrieval changes, so it does not yet meet this target.
6. The deterministic prompt-grounding fault-injection test exists (`evals/test_fault_injection.py`) and is run by `eval-gate.yml`; a red/green screenshot pair is saved in `docs/images/`. What remains is an end-to-end PR-generated-answer regression demo and saved action-run evidence.
7. Keep the README results, caveats, and failure-mode tables current; state the 50-case sample size and model/judge limitations beside the metrics.

The workflow now runs on PR/push and supports manual dispatch, but thresholds and generation-in-CI behavior are still uncalibrated. It can enforce baseline-relative regression checks on frozen baseline answers, but it is not a PR-generated-answer regression blocker. Use Ollama on the GitHub runner with one worker rather than running CI scoring on the developer laptop; keep the fixed sample at 50. The 50-case RAGAS/DeepEval results are diagnostic and do not replace the separate deterministic, provider-free test suite.

Keep [ANSWER_GENERATION_PLAN.md](./ANSWER_GENERATION_PLAN.md) as the answer-path implementation reference and [RETRIEVAL_AND_ANSWER_EVALUATION_PLAN.md](./RETRIEVAL_AND_ANSWER_EVALUATION_PLAN.md) as the detailed evaluation record and acceptance plan.

## Planned observability and MCP scope

- **Observability and tracing:** partially implemented. Opt-in spans cover retrieval, fusion, context preparation, generation, and LLM call; evaluation `run_id`/`case_id` and safe operational metadata are attached. Still open: a request-boundary ID, generic redaction helper, MCP tool spans, end-to-end exporter evidence, sanitized walkthrough, and controlled failure/retry test. Keep tracing optional for local execution and tests.
- **Knowledge-base MCP server:** partially implemented. A separately runnable FastMCP server exposes `search_docs`, `get_doc`, `list_collections`, plus write-capable `ingest_url` and `summarize`; input/output uses Pydantic and provenance is preserved. Authentication is a single bearer token with tool-level permissions (not OAuth). Both stdio and Streamable HTTP transports are supported. Setup instructions for MCP Inspector and clients exist, but no Inspector evidence artifact is committed. `ingest_url` fetches URLs and writes to the index without a domain allowlist, size limit, structured error codes, audit log, or threat-model section; treat it as unsafe by default. MCP tool-call spans are not implemented. A duplicate RAG implementation remains out of scope, and the MCP server does not block retrieval and answer evaluation.

## Later ingestion work

- **Metadata extraction:** preserve reliable structural metadata now. Add lightweight extracted fields only after the retrieval baseline shows a need, and consider semantic/LLM extraction much later.
- **Deduplication:** postpone active exact or near-duplicate removal until duplicate patterns and false-positive risks are measured.
- **Incremental indexing:** postpone until the vector store and stable chunk IDs are implemented; begin with full deterministic rebuilds.
- **Aggressive trimming:** defer broader cleaning. Keep only line-ending normalization and edge-whitespace trimming for the baseline.
