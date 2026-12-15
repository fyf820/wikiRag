# wikiRag — evaluation-driven modular RAG system

[![deterministic-evaluation](https://github.com/fyf820/wikiRag/actions/workflows/deterministic-evaluation.yml/badge.svg)](https://github.com/fyf820/wikiRag/actions/workflows/deterministic-evaluation.yml)
[![eval-gate](https://github.com/fyf820/wikiRag/actions/workflows/eval-gate.yml/badge.svg)](https://github.com/fyf820/wikiRag/actions/workflows/eval-gate.yml)
![python](https://img.shields.io/badge/python-3.12-blue)
![tests](https://img.shields.io/badge/tests-pytest-informational)

A modular retrieval-augmented generation (RAG) pipeline for grounded question
answering over a Wikipedia-derived corpus, built so that **retrieval and
generation changes can be measured, not just felt**. Hybrid retrieval, optional
cross-encoder reranking, an evaluation harness (RAGAS / DeepEval), CI
regression gates with fault injection, and optional OpenTelemetry tracing are
all part of the same pipeline.

**Companion project:** [wikiAgent](https://github.com/fyf820/wikiAgent) — a
LangGraph research agent that consumes this project's MCP server
(`search_docs`, `get_doc`, `list_collections`) to answer multi-step research
questions with verified citations.

---

## Why this project

Most RAG demos fail in the same two places: nobody can say *why* hybrid search
beat dense-only search on *their* data, and nobody notices when a prompt change
quietly breaks grounding. This project treats those as first-class problems:

- **Retrieval is chosen by metrics, not by habit.** Dense + BM25 + RRF hybrid
  retrieval was adopted only after it beat pure-vector and pure-BM25 baselines
  on a frozen 2,399-question test set (numbers below).
- **Evaluation is part of the pipeline**, not a separate notebook: golden sets,
  metric runners, CI thresholds, and a prompt-grounding fault-injection test
  that fails (red) when grounding instructions are removed and passes (green)
  when they are restored.
- **Honesty over headline numbers.** Relevance labels in the dataset are used
  as provided and are *not* independently adjudicated; every result below is
  therefore labelled provisional where that is the case.

## Highlights

- **Modular pipeline** — ingestion, chunking, embeddings, retrieval
  (vector / BM25 / hybrid / reranker), generation with citations, evaluation,
  tracing, MCP server, agent interface.
- **Hybrid retrieval with measurable lift** — dense embeddings + BM25 fused by
  Reciprocal Rank Fusion (k=60); cross-encoder reranking available but **kept
  opt-in** (see results and limitations).
- **Three evaluation layers** — 2,399-question retrieval baseline, a 500-question
  paired A/B on frozen samples, and a 50-case RAGAS / DeepEval answer-quality
  pilot with staged manual-review tooling. Labels remain provisional.
- **CI quality gates** — `evals/test_rag_quality.py` baseline-relative
  regression thresholds plus `evals/test_fault_injection.py` prompt-grounding
  fault injection (red/green demo screenshots in `docs/images/`).
- **Privacy-preserving observability** — optional OpenTelemetry spans for
  dense retrieval, BM25, RRF, reranking, context preparation and generation.
  Off by default; spans carry operational metadata and source IDs only — no
  question, prompt, answer or document text. Langfuse Cloud supported.

## Architecture

```text
documents ─► ingestion ─► chunking ─► embeddings ─► index
                                                    │
question ─────────────────────────────────────────► │
                    ┌───────────────────────────────┘
                    ▼
        retrieval: dense ┐
                    + BM25 ├──► RRF (k=60) ─► [optional cross-encoder rerank]
                    └──────┘                         │
                    │                                ▼
                    └──────────────► context preparation ─► generation (citations)
                                                              │
                                                              ▼
                                     evaluation (retrieval metrics / RAGAS / DeepEval)
                                     tracing (OpenTelemetry spans, off by default)
                    ┌───────────────────────────────────────────────────────────┐
                    │  MCP server: search_docs / get_doc / list_collections     │
                    └───────────────────────────────────────────────────────────┘
                                        ▲
                                        │  consumed by the wikiAgent application layer
```

## Project layout

- `src/api/` — reserved package for a future HTTP API (currently a placeholder)
- `src/ingestion/` — document discovery, loading, and incremental updates
- `src/chunking/` — document parsing and chunking strategies
- `src/embeddings/` — embedding providers and batch indexing
- `src/retrieval/` — vector, keyword, hybrid, and reranking components
- `src/generation/` — prompts, response generation, and citations
- `src/evaluation/` — golden datasets and retrieval/answer metrics
- `src/tracing/` — tracing, metrics, and observability
- `src/config/` — environment and application configuration
- `src/agent/` — orchestration and future tool workflows
- `tests/unit/` — component tests
- `tests/integration/` — end-to-end service tests
- `tests/evaluation/` — RAG quality regressions
- `evals/` — frozen golden sets, answer artifacts, metric runners, CI gate tests
- `data/documents/` — local sample documents and ingestion fixtures
- `data/eval/` — evaluation datasets and expected results
- `docs/planning/` — planning documents and phase summaries
- `docs/decisions/` — architectural decision records (ADRs)

---

## Results

All numbers below are reproduced from `evals/` and `docs/planning/`. They carry
their own caveats — read them before quoting.

### Retrieval baseline — 2,399 test questions

Hybrid retrieval (dense + BM25 + RRF, k=60) versus single-path baselines:

| Metric (2,399 questions) | Hybrid (dense + BM25 + RRF) | Pure vector | Pure BM25 |
| --- | ---: | ---: | ---: |
| Recall@5 | 96.00% | — | — |
| Recall@10 | 97.25% | 93.58% | 96.17% |
| MRR | 0.935 | — | — |
| nDCG@10 | 0.944 | — | — |

Hybrid retrieval became the default path on this evidence.

### Paired retrieval comparison — 500 frozen questions

| Metric (500 frozen questions) | Baseline: RRF200 | Current: RRF200 + cross-encoder | Change |
| --- | ---: | ---: | ---: |
| Recall@5 | 97.0% | 97.6% | +0.6 pp |
| Recall@10 | 97.4% | 98.0% | +0.6 pp |
| MRR | 0.9484 | 0.9677 | +0.0193 |
| nDCG@10 | 0.9544 | 0.9702 | +0.0158 |
| Top-10 coverage | 486/500 | 490/500 | +4 cases |

These retrieval numbers are **provisional**: the source relevance labels have
not all been independently checked. The reranker stays opt-in, and this
comparison does not establish answer-quality improvement.

### Answer-quality pilot — 50 fixed cases (RAGAS / DeepEval judge)

| Metric (50 fixed cases) | Baseline answers | Context-reviewed revision | Change |
| --- | ---: | ---: | ---: |
| Faithfulness (RAGAS) | 0.598 | 0.604 | +0.006 |
| Answer relevancy (RAGAS) | 0.685 | 0.728 | +0.043 |
| Answer completeness (DeepEval GEval) | 0.162 | 0.202 | +0.040 |

Exploratory estimates only, from a local `qwen2.5:3b` judge, on three metrics.
The revised answers were edited after references were inspected, so this is a
development comparison rather than a blind evaluation; context precision /
recall and citation support were not scored on this run.

Full history, decisions, and caveats:
[Phase 5 summary](docs/planning/PHASE5_SUMMARY.md).

---

## Quick start

Requirements: 64-bit **Python 3.12** (the dataset package depends on PyArrow)
and, for local generation, **Ollama** serving `qwen2.5:7b`.

```powershell
py -3.12 -m pip install -e .
py -3.12 -m ingestion.download_hf_dataset

$env:PYTHONPATH = "src"
py -3.12 -m generation.local_rag "What is BM25 used for?"
```

The project uses [neural-bridge/rag-dataset-12000](https://huggingface.co/datasets/neural-bridge/rag-dataset-12000).
The download script prepares raw rows, normalized document records, and
retrieval/answer evaluation cases under `data/`. The Hugging Face cache and
prepared large JSONL files are local data and are not committed.

Override the model or index when needed: `--ollama-model`, `--index`.

## Testing

```powershell
$env:PYTHONPATH = "src"
py -3.12 -m pytest -q                        # unit + integration + evaluation suites
py -3.12 -m pytest evals/test_fault_injection.py -q   # prompt-grounding fault injection
```

The suites cover component behaviour, end-to-end service paths, and RAG quality
regressions — **126 tests collected** (`py -3.12 -m pytest --collect-only -q`);
CI runs them on every pull request and push to `main`.

The `deterministic-evaluation` workflow runs on every pull request and push to
`main`; `eval-gate.yml` also runs on pull requests and pushes to `main`, and
supports manual `workflow_dispatch`. `eval-gate.yml` regenerates the 50 answers
with the pull request's generation code from the frozen golden contexts, then
scores them against baseline-relative thresholds. Retrieval contexts remain
frozen, so retrieval changes are not yet exercised by this gate. Both workflows
are referenced at the top of this README as status badges.

### Evaluation CI gate (P1)

| Component | File | Trigger |
|-----------|------|---------|
| Quality thresholds (regression guard) | `evals/test_rag_quality.py` | PR / push to `main` |
| Prompt grounding guard (fault injection) | `evals/test_fault_injection.py` | PR / push to `main` |

Baseline scores (50-case golden set) are provisional measurements from Ollama
`qwen2.5:3b` on the original answers. They are **not** industry-standard
thresholds — they are baseline-relative regression guards. A PR fails only when
a metric drops more than its tolerance below baseline, not when it misses an
arbitrary floor.

| Metric | Baseline | Tolerance | CI Threshold |
|--------|----------|-----------|--------------|
| Faithfulness (RAGAS) | 0.598 | −0.05 | ≥ 0.548 |
| Answer Relevancy (RAGAS) | 0.685 | −0.07 | ≥ 0.615 |
| Answer Completeness (DeepEval GEval) | 0.162 | −0.15 | ≥ 0.012 |
| Context Precision | 0.425 | −0.10 | ≥ 0.325 |
| Context Recall | 1.000 | −0.15 | ≥ 0.850 |
| Citation Support | 0.200 | −0.10 | ≥ 0.100 |

Fault-injection demo (red/green cycle):

1. **Green (normal):** `pytest evals/test_fault_injection.py -v` — all tests pass.
2. **Red (broken):** remove `using only the numbered passages` from
   `build_prompt()` in `src/generation/answer_generator.py`, then re-run —
   `test_prompt_contains_grounding_phrase` fails.
3. **Restore:** put the grounding instruction back — all tests pass again.

![CI green — all fault-injection tests passing](docs/images/ci-eval-green.png)
![CI red — grounding phrase missing, test fails](docs/images/ci-eval-red.png)
![Prompt diff — normal vs broken prompt](docs/images/prompt-diff.png)

### RAG quality evaluation details

The active frozen evaluation corpus is
[`evals/golden_set.jsonl`](evals/golden_set.jsonl): exactly 50 cases in
RAGAS-compatible `question`, `ground_truth`, and `contexts` columns, with
`case_id` and provenance fields. It is a fixed, seeded sample balanced across
`smoke-v1` and `representative-500-v1` (25 each). The previous 100-case file is
retained as [`evals/golden_set-100-v1-archive.jsonl`](evals/golden_set-100-v1-archive.jsonl)
for historical reproduction.

Source relevance labels and references are dataset-provided and not
independently adjudicated, so this remains a **provisional evaluation set**,
not fully human-verified gold data. The active
[`evals/candidate_answers.jsonl`](evals/candidate_answers.jsonl) contains a
matching 50-answer baseline.

Run the judge evaluation locally with Ollama (no cloud API key needed):

```powershell
$env:OLLAMA_JUDGE_MODEL      = "qwen2.5:3b"
$env:OLLAMA_EMBEDDING_MODEL  = "nomic-embed-text"
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
python -m pip install -e ".[eval,dev]"
python -m evals.run_quality_eval --min-cases 50 --max-workers 1
python -m pytest evals/test_rag_quality.py -q
```

RAGAS scores faithfulness, answer relevancy, context precision, and context
recall. DeepEval GEval scores citation support and answer completeness.

Observed failure modes in the 50-case review (kept as a record of where the
system breaks, not as marketing):

- **Malformed or truncated answers:** `test-420` had a broken fragment instead
  of the requested character list; `test-707` ended mid-sentence; `test-1679`
  stopped before giving the product's uses.
- **Missed answer details:** `test-988` omitted the pre-participation exam;
  `test-926` omitted some supported recipe variations; `test-192` omitted the
  event dates.
- **Wrong or unsupported claims:** `test-2257` gave the wrong database concern;
  `test-2159` answered with a generic growth statement instead of naming
  developments; `test-1873` gave an unrelated hard-drive detail. `test-487` was
  initially flagged, but later inspection confirmed the retrieved passage
  supports the handling/toxin claim.
- **Evidence gaps:** some contexts did not contain a supportable answer, such
  as `test-60`; an abstention is appropriate there until retrieval supplies
  evidence.
- **Judge uncertainty:** the current judge is a small local model, source
  labels and references are provisional, and the reviewed revision saw the
  reference answers. Score changes are not independent evidence that answer
  quality improved generally.

---

## Observability and tracing

The local answer path has optional OpenTelemetry spans for dense retrieval,
BM25, RRF, optional cross-encoder reranking, context preparation, and
generation. Tracing is off by default. Spans contain operational metadata and
source IDs only; they do not include the question, prompt, answer, or document
text. Token, cost, and latency are recorded for the LLM generation span.

```powershell
python -m pip install -e ".[tracing]"
$env:RAG_TRACING_ENABLED = "true"
$env:OTEL_EXPORTER_OTLP_TRACES_ENDPOINT = "https://your-collector.example/api/public/otel/v1/traces"
$env:OTEL_EXPORTER_OTLP_HEADERS = "Authorization=Basic <base64(public_key:secret_key)>,x-langfuse-ingestion-version=4"
```

Langfuse Cloud is supported via `LANGFUSE_PUBLIC_KEY` and
`LANGFUSE_SECRET_KEY` in `.env` (endpoint and Basic auth are auto-configured).
Never commit credentials.

To run with evaluation trace linking:

```powershell
py -3.12 -m generation.local_rag "What is BM25 used for?" --run-id <run-uuid> --case-id <case-id>
```

## Limitations and next steps

Stated plainly, because they are the parts a reviewer should check first:

- **Provisional labels.** Dataset-provided relevance labels and references have
  not been independently adjudicated; retrieval and answer scores inherit that
  uncertainty.
- **Reranker stays opt-in.** It improves the paired retrieval metrics but adds
  latency — one recorded reranked case took 2,595.95 seconds, an outlier that
  needs separate operational handling. Promotion is not recommended from the
  retrieval score alone.
- **Quality thresholds are baseline-relative.** `evals/test_rag_quality.py`
  fails only when a metric drops more than its tolerance below
  `evals/baseline_scores.json`; there are no absolute 0.70 floors. The
  baselines and tolerances are provisional and must be re-validated before
  being treated as production quality bars.
- **The eval gate regenerates answers from PR code.** `eval-gate.yml` runs
  `evals/regenerate_gate_answers.py` to rebuild `candidate_answers.jsonl` with
  the PR's `OllamaGenerator` and the frozen golden contexts, then scores all six
  metrics against baseline-relative thresholds. The golden set, baseline, and
  gate scripts are tracked; regenerated answers and the report are workflow
  artifacts. This is an answer-generation regression check: retrieval is still
  frozen, and scores remain provisional LLM-judge estimates.
- **Local-only serving.** Generation runs through a local Ollama model; there is
  no production deployment, autoscaling, or multi-tenant API surface here.
- **Outstanding tracing work.** Evaluation `run_id`/`case_id` and safe
  operational metadata are already attached to spans. A request-boundary ID,
  generic redaction helper, MCP tool spans, an end-to-end exporter evidence
  artifact, a sanitized trace walkthrough, and a controlled failure/retry test
  remain open (see
  [observability plan](docs/planning/OBSERVABILITY_AND_MCP_IMPLEMENTATION_PLAN.md)).

## Related

- [wikiAgent](https://github.com/fyf820/wikiAgent) — LangGraph research agent
  (TAO cycle, guardrails, citation verification) that consumes this MCP server.

## License

MIT — see [LICENSE](LICENSE). 中文说明见 [README.zh-CN.md](README.zh-CN.md)。