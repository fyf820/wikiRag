# RAG Agent

A modular retrieval-augmented generation agent with evaluation built into the development workflow.

## Project layout

- `src/api/` — HTTP API and request models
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
- `data/documents/` — local sample documents and ingestion fixtures
- `data/eval/` — evaluation datasets and expected results
- `docs/planning/` — planning documents and implementation plans
- `docs/decisions/` — architectural decision records (ADRs)

Planning belongs in `docs/planning/`; add the project's planning document as `docs/planning/PROJECT_PLAN.md` whenever it is ready.

## Dataset setup

The project uses [neural-bridge/rag-dataset-12000](https://huggingface.co/datasets/neural-bridge/rag-dataset-12000). Use 64-bit Python 3.12 or later because this dataset package depends on PyArrow.

```bash
py -3.12 -m pip install -e .
py -3.12 -m ingestion.download_hf_dataset
```

The script downloads the Hugging Face dataset and prepares:

- Raw rows in `data/documents/huggingface/neural-bridge__rag-dataset-12000/`
- Normalized document records in the same directory
- Retrieval and answer evaluation cases in `data/eval/`

The Hugging Face cache and prepared large JSONL files are local data and should not be committed.

## Suggested first implementation

1. Add document loading and chunking — baseline paragraph-aware chunking implemented.

2. Implement vector indexing and retrieval.
3. Generate grounded answers with citations.

   With Ollama running and the local test index available:

   ```bash
   $env:PYTHONPATH="src"
   py -3.12 -m generation.local_rag "What is BM25 used for?"
   ```

   The default local model is the general-purpose `qwen2.5:7b` model. Override it with `--ollama-model` when needed, and override the index with `--index`.

4. Build an initial evaluation dataset.
5. Measure retrieval and answer quality.
6. Add hybrid retrieval and reranking only where metrics show a need.


## RAG quality evaluation

For a concise history of Phase 5 retrieval/answer evaluation, its decisions and caveats, and resume-ready project wording, see the [Phase 5 summary](docs/planning/PHASE5_SUMMARY.md).

The active frozen evaluation corpus is [`evals/golden_set.jsonl`](evals/golden_set.jsonl): exactly 50 cases in RAGAS-compatible `question`, `ground_truth`, and `contexts` columns, with `case_id` and provenance fields. It is a fixed, seeded sample balanced across `smoke-v1` and `representative-500-v1` (25 each). The previous 100-case file is retained as [`evals/golden_set-100-v1-archive.jsonl`](evals/golden_set-100-v1-archive.jsonl) for historical reproduction; the active Phase 5 answer-evaluation scope is 50 cases. Source relevance labels and references are dataset-provided and not independently adjudicated, so this remains a **provisional evaluation set**, not fully human-verified gold data. The active [`evals/candidate_answers.jsonl`](evals/candidate_answers.jsonl) contains a matching 50-answer baseline.

Install the optional evaluation tools and run the judge evaluation locally with Ollama (no cloud API key is needed). The fixed 50-case run uses one worker to limit resource pressure:

```powershell
$env:OLLAMA_JUDGE_MODEL="qwen2.5:3b"
$env:OLLAMA_EMBEDDING_MODEL="nomic-embed-text"
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
python -m pip install -e ".[eval,dev]"
python -m evals.run_quality_eval --min-cases 50 --max-workers 1
python -m pytest evals/test_rag_quality.py -q
```

RAGAS scores faithfulness, answer relevancy, context precision, and context recall. DeepEval GEval scores citation support and answer completeness.

The fixed 50-case answer-quality run used `qwen2.5:3b` and `nomic-embed-text`. On the original answers, scores were faithfulness 0.598, answer relevancy 0.685, and answer completeness 0.162. A context-reviewed development revision changed 18 answers; rescoring gave 0.604, 0.728, and 0.202 respectively. These runs omit context precision/recall and citation support, and the revised answers were edited after references were inspected, so the comparison is not blind and must not be presented as an independent quality result. Details are in [`evals/quality_results-ollama-quality-sample-50-v1.json`](evals/quality_results-ollama-quality-sample-50-v1.json), [`evals/quality_results-ollama-quality-sample-50-v2-context-reviewed.json`](evals/quality_results-ollama-quality-sample-50-v2-context-reviewed.json), and [`evals/quality-sample-50-v2-review.md`](evals/quality-sample-50-v2-review.md). The older 12-case pilot and its manual reviews are historical diagnostics; they do not determine the active sample size.

The score floors of 0.70 are provisional. The `.github/workflows/eval-gate.yml` workflow is still manual-only and evaluates frozen answers; it does not regenerate answers from the pull request's prompt or retrieval code. The planned PR blocker must exercise the changed RAG path on this same 50-case set, upload the score report, and fail below an agreed baseline. Do not describe that end-to-end PR gate as implemented until the prompt fault-injection check has shown red when grounding instructions are removed and green when restored.

A separate six-metric diagnostic on the first 10 cases produced per-case scores and judge explanations in [`evals/quality-sample-50-six-metrics-v1/score-human-review-comparison-batch-01.md`](evals/quality-sample-50-six-metrics-v1/score-human-review-comparison-batch-01.md). The small local judge contradicted visible evidence on several cases, so this run is evidence that judge calibration is unresolved, not a reason to tune answers to its scores. In particular, the earlier `test-487` unsupported-claim flag was incorrect: inspection of the full retrieved passage shows that the handler/toxin claim is supported.

### Baseline vs current answer-quality scores

These are exploratory estimates on the same 50 cases from Ollama `qwen2.5:3b`; they cover three metrics only. The revised answers were edited after inspecting the questions, contexts, and references, so this is a development comparison rather than a blind evaluation.

| Metric (50 fixed cases) | Baseline answers | Context-reviewed revision | Change |
| --- | ---: | ---: | ---: |
| Faithfulness (RAGAS) | 0.598 | 0.604 | +0.006 |
| Answer relevancy (RAGAS) | 0.685 | 0.728 | +0.043 |
| Answer completeness (DeepEval GEval) | 0.162 | 0.202 | +0.040 |

Answer relevancy crossed 0.70, while faithfulness and completeness remain below that provisional floor. Context precision, context recall, and citation support have not been scored on this 50-case run.

### Answer-quality failure modes in the 50-case review

- **Malformed or truncated answers:** `test-420` had a broken fragment instead of the requested character list; `test-707` ended mid-sentence; `test-1679` stopped before giving the product's uses.
- **Missed answer details:** `test-988` omitted the pre-participation exam; `test-926` omitted some supported recipe variations; `test-192` omitted the event dates.
- **Wrong or unsupported claims:** `test-2257` gave the wrong database concern; `test-2159` answered with a generic growth statement instead of naming developments; `test-1873` gave an unrelated hard-drive detail. `test-487` was initially flagged, but later inspection confirmed that the retrieved passage supports the answer's handling/toxin claim.
- **Evidence gaps:** some contexts did not contain a supportable answer, such as `test-60`; an abstention is appropriate in those cases until retrieval supplies evidence.
- **Judge uncertainty:** the current judge is a small local model, source labels and references are provisional, and the reviewed revision saw the reference answers. Do not treat the score changes as independent evidence that answer quality improved generally.

### Baseline vs current retrieval metrics

| Metric (500 frozen questions) | Baseline: RRF200 | Current: RRF200 + cross-encoder | Change |
| --- | ---: | ---: | ---: |
| Recall@5 | 97.0% | 97.6% | +0.6 pp |
| Recall@10 | 97.4% | 98.0% | +0.6 pp |
| MRR | 0.9484 | 0.9677 | +0.0193 |
| nDCG@10 | 0.9544 | 0.9702 | +0.0158 |
| Top-10 coverage | 486/500 | 490/500 | +4 cases |

These retrieval numbers are provisional because the source relevance labels have not all been independently checked. The reranker remains opt-in; this comparison does not establish answer quality.

### Observed failure modes

- **Retrieval misses:** RRF200 missed 14 relevant cases at top 10; reranking missed 10. Reranking recovered five RRF200 misses and lost one case RRF200 had retrieved.
- **Latency risk:** one recorded reranked case took 2,595.95 seconds. The outlier is not representative of typical retrieval latency and needs separate operational handling; reranker promotion is not recommended from the retrieval score alone.
- **Answer quality:** staged answer comparisons found abstentions, incomplete answers, citation-support problems, and some ambiguous questions / insufficient-evidence cases. Human review identified question-context limitations in several cases. Those answer judgments remain a separate, limited review and are not RAGAS/DeepEval scores.
- **Evaluation limitations:** this CI workflow evaluates checked-in answers against frozen contexts; it does not rebuild the local corpus/index or generate fresh answers from each pull request's code. It is a repeatable answer-artifact quality gate, not an end-to-end retrieval regression test. The separate provider-free deterministic workflow remains the code-level gate for deterministic retrieval/evaluation behavior.

## Evaluation CI Gate (P1)

The project includes a CI-gated evaluation workflow that prevents prompt or retrieval regressions from reaching `main`.

### What it checks

| Component | File | Trigger |
|-----------|------|---------|
| Quality thresholds (regression guard) | `evals/test_rag_quality.py` | PR / push to `main` |
| Prompt grounding guard (fault injection) | `evals/test_fault_injection.py` | PR / push to `main` |

### Baseline scores (50-case golden set)

These are provisional measurements from Ollama `qwen2.5:3b` on the original answers. They are **not** industry-standard thresholds — they are baseline-relative regression guards. A PR fails only when a metric drops *more than its tolerance* below baseline, not when it misses an arbitrary 0.70 floor.

| Metric | Baseline | Tolerance | CI Threshold |
|--------|----------|-----------|--------------|
| Faithfulness (RAGAS) | 0.598 | −0.05 | ≥ 0.548 |
| Answer Relevancy (RAGAS) | 0.685 | −0.07 | ≥ 0.615 |
| Answer Completeness (DeepEval) | 0.162 | −0.15 | ≥ 0.012 |
| Context Precision | 0.425 | −0.10 | ≥ 0.325 |
| Context Recall | 1.000 | −0.15 | ≥ 0.850 |
| Citation Support | 0.200 | −0.10 | ≥ 0.100 |

### Fault-injection demo (red/green cycle)

To verify the gate catches regressions:

1. **CI green (normal):** Run `pytest evals/test_fault_injection.py -v` — all 7 tests pass.
2. **CI red (broken):** Remove `using only the numbered passages` from `build_prompt()` in `src/generation/answer_generator.py`, then run the same command — `test_prompt_contains_grounding_phrase` fails.
3. **Restore:** Put the grounding instruction back — all tests pass again.

![CI green — all fault-injection tests passing](docs/images/ci-eval-green.png)
![CI red — grounding phrase missing, test fails](docs/images/ci-eval-red.png)
![Prompt diff — normal vs broken prompt](docs/images/prompt-diff.png)

### How to run locally

```powershell
# Generate quality results (requires Ollama)
python -m evals.run_quality_eval --golden evals/golden_set.jsonl --answers evals/candidate_answers.jsonl --min-cases 50 --max-workers 1 --output evals/quality_results.json

# Run regression gate
pytest evals/test_rag_quality.py -v

# Run fault-injection guard (no Ollama needed)
pytest evals/test_fault_injection.py -v

# Print prompt diff for documentation
pytest evals/test_fault_injection.py::test_print_prompt_diff -s
```

### Limitations

- The 50-case golden set is provisional; labels are dataset-provided, not independently human-verified.
- Context precision, recall, and citation support were only measured on the first 10 cases.
- Thresholds are baseline-relative and should be re-validated before treating them as production quality bars.

## Observability and tracing (Phase 6 complete)

The local answer path has optional OpenTelemetry spans for dense retrieval, BM25, RRF, optional cross-encoder reranking, context preparation, and generation. Tracing is off by default. Spans contain operational metadata and source IDs only; they do not include the question, prompt, answer, or document text. Token, cost, and latency are recorded for the LLM generation span.

Install the optional dependencies and configure an OTLP collector before enabling export:

```powershell
python -m pip install -e ".[tracing]"
$env:RAG_TRACING_ENABLED="true"
$env:OTEL_EXPORTER_OTLP_TRACES_ENDPOINT="https://your-collector.example/api/public/otel/v1/traces"
$env:OTEL_EXPORTER_OTLP_HEADERS="Authorization=Basic <base64(public_key:secret_key)>,x-langfuse-ingestion-version=4"
```

Langfuse Cloud is also supported via `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` in `.env`, which auto-configure the endpoint (`https://cloud.langfuse.com/api/public/otel/v1/traces`) and Basic auth.

For Langfuse Cloud, get your keys from Settings → API Keys and add them to `.env`:

```env
RAG_TRACING_ENABLED=true
OTEL_SERVICE_NAME=rag-agent
LANGFUSE_PUBLIC_KEY=pk-lf-your-public-key
LANGFUSE_SECRET_KEY=sk-lf-your-secret-key
HF_HUB_OFFLINE=1
```

If the collector requires authentication, set `OTEL_EXPORTER_OTLP_HEADERS` using the collector's documented format. Do not commit credentials. Linking eval case IDs into spans, validating an exporter end to end, and testing a controlled failure are still outstanding. See [the observability implementation plan](docs/planning/OBSERVABILITY_AND_MCP_IMPLEMENTATION_PLAN.md).

To run with evaluation trace linking:

```powershell
py -3.12 -m generation.local_rag "What is BM25 used for?" --run-id <run-uuid> --case-id <case-id>
```
