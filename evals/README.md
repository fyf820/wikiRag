# RAG quality gate

> Local artifact note: this evals/ directory is currently gitignored. The commands and status below describe the local evaluation workspace; the artifacts are not available in a clean GitHub checkout unless restored or explicitly committed.

- `golden_set.jsonl`: the active, frozen 50-case RAGAS-compatible set, balanced 25/25 between `smoke-v1` and `representative-500-v1`. The former 100-case set is archived as `golden_set-100-v1-archive.jsonl`. Labels and references remain provisional; see row provenance.
- `candidate_answers.jsonl`: the active 50-answer baseline matched exactly to the golden-set IDs. The former 86-answer artifact is archived as `candidate_answers-86-v1-archive.jsonl`.
- `run_quality_eval.py`: scores matched answers with local Ollama models; no cloud API key is needed. For the resource-capped workflow, use `qwen2.5:3b`, `nomic-embed-text`, and one worker.
- `test_rag_quality.py`: checks the frozen answer report against **baseline-relative regression thresholds** defined in `baseline_scores.json` (not absolute 0.70 floors). It requires at least 10 scored cases; runs with 10–49 cases emit a warning and exit green, while CI passes `--min-cases 50`.
- `test_fault_injection.py`: deterministic prompt-grounding guard (fails when grounding instructions are removed).
- `.github/workflows/eval-gate.yml`: runs on `pull_request` to `main`, `push` to `main`, and `workflow_dispatch`. It first regenerates `evals/candidate_answers.jsonl` with `evals/regenerate_gate_answers.py` using the PR's `OllamaGenerator` and the frozen golden contexts, then scores all six metrics against baseline-relative thresholds. It is an answer-generation regression gate; retrieval contexts remain frozen, so retrieval changes are not exercised.

For a local run, start Ollama and download the smaller judge and embedding models first:

```powershell
$env:OLLAMA_JUDGE_MODEL="qwen2.5:3b"
$env:OLLAMA_EMBEDDING_MODEL="nomic-embed-text"
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
python -m pip install -e ".[eval,dev]"
python -m evals.run_quality_eval --min-cases 50 --max-workers 1
python -m pytest evals/test_rag_quality.py -q
```

Set `OLLAMA_BASE_URL`, `OLLAMA_JUDGE_MODEL`, `OLLAMA_ANSWER_MODEL`, or `OLLAMA_EMBEDDING_MODEL` to override defaults. The workflow regenerates answers from the PR's generation code (`OLLAMA_ANSWER_MODEL`, default `qwen2.5:7b`) with frozen contexts, then scores with the judge (`OLLAMA_JUDGE_MODEL`, default `qwen2.5:3b`). Thresholds are provisional baseline-relative regression guards; labels are not independently human-adjudicated.

> Historical note: experiments and commands below that use the previous 100-case cohort should pass `--golden evals/golden_set-100-v1-archive.jsonl`. The active Phase 5 quality set is 50 cases; do not expand current answer-quality runs to 100 or 500 cases.

### Lower-resource local scoring

The evaluator defaults to one concurrent RAGAS worker (`--max-workers 1`) to limit pressure on local CPU/GPU memory. Use a small balanced pilot before a full scoring run:

```powershell
$env:OLLAMA_JUDGE_MODEL="qwen2.5:3b"
$env:OLLAMA_EMBEDDING_MODEL="nomic-embed-text"
python -m evals.run_quality_eval --golden evals/golden_set-100-v1-archive.jsonl --answers evals/candidate_answers-heldout-88-after-parser-v1.jsonl --limit 12 --min-cases 12 --max-workers 1 --output evals/quality_results-heldout-pilot-12.json
```

The 3B judge can reduce local resource use, but its scores should not be directly compared with results from the 7B judge. The evaluator currently writes its aggregate at the end of a run, so interruption loses that run's partial metric work; avoid starting the full 88-case scoring job on a machine that is showing resource pressure.

To reduce work for an answer-quality pilot, pass only the metrics that are needed. The following runs three cases with faithfulness, answer relevancy, and answer completeness. It skips context precision/recall (retrieval metrics for frozen contexts) and citation support, which can be reviewed separately on a targeted sample:

```powershell
$env:OLLAMA_JUDGE_MODEL="qwen2.5:3b"
$env:OLLAMA_EMBEDDING_MODEL="nomic-embed-text"
python -m evals.run_quality_eval --provider ollama --golden evals/golden_set-100-v1-archive.jsonl --answers evals/candidate_answers-score-improved-pilot-12.jsonl --limit 3 --min-cases 3 --max-workers 1 --metrics faithfulness answer_relevancy answer_completeness --output evals/quality_results-ollama-low-resource-pilot-3.json
```

This reduced pilot completed on 2026-11-24 in about 45 seconds using `qwen2.5:3b` and `nomic-embed-text`, with no concurrency. It covered `test-1589`, `test-33`, and `test-1578`. Scores were faithfulness 0.556, answer relevancy 0.547, and answer completeness 0.433. These are exploratory estimates from a smaller judge on only three cases, so do not compare them directly with the earlier 7B judge scores or treat them as stable quality rates.

The 12-case held-out pilot completed on 2026-11-22 using `qwen2.5:7b`, `nomic-embed-text`, and one RAGAS worker. Scores are in `quality_results-heldout-pilot-12-qwen7b.json`: faithfulness 1.000, answer relevancy 0.747, context precision 0.979, context recall 1.000, citation support 0.800, and answer completeness 0.567. This was a balanced sample across the two source groups, but 12 cases and a local model judge are not enough to estimate general performance. It used frozen contexts and did not rerun retrieval.

### Evaluation through your OpenCode model

Use `--provider opencode-server` to send judge prompts to the OpenCode server already configured on your machine. This uses OpenCode's one-shot generation API, so the Python runner does not load Qwen 7B. It keeps `nomic-embed-text` on Ollama for embeddings; only this smaller embedding model remains local. The OpenCode server must have a working model configured and selected.

In one PowerShell window, start the server bound to this computer only:

```powershell
opencode serve --hostname 127.0.0.1 --port 4096
```

In another PowerShell window, set `OPENCODE_MODEL` to a model shown by `opencode models` in `provider/model` form. If it is omitted, the evaluator uses the server's configured default model.

```powershell
$env:OPENCODE_MODEL = "<provider/model-from-opencode-models>"
python -m evals.run_quality_eval --provider opencode-server --golden evals/golden_set-100-v1-archive.jsonl --answers evals/candidate_answers-heldout-88-after-parser-v1.jsonl --limit 12 --min-cases 12 --max-workers 1 --output evals/quality_results-opencode-server-pilot-12.json
```

The RAGAS judge and DeepEval judge both go through OpenCode; the embedding model remains local. For fully hosted judging and embeddings, use the Console API option below.

### Hosted evaluation through OpenCode Console API

`--provider opencode` sends RAGAS judging, DeepEval judging, and embeddings to OpenCode's OpenAI-compatible inference endpoints. This avoids loading the local Qwen model and embedding model. OpenCode's Console inference API requires a Console API key; free chat models work only inside OpenCode and are rejected for external API requests. Use an enabled paid model or a Go plan model, and note that hosted calls may incur usage charges. The question, answer, reference, and retrieved contexts are sent to OpenCode's hosted service.

1. In OpenCode Console, create an API key and ensure the account/plan has access to the chat and embedding models.
2. Set `OPENCODE_JUDGE_MODEL` to the exact chat model ID available to that key. The embedding defaults to `text-embedding-3-small`.
3. Set the key in the shell environment without committing it. The following prompt stores it only in the current PowerShell session:

```powershell
$secret = Read-Host "OpenCode API key" -AsSecureString
$env:OPENCODE_API_KEY = ([System.Net.NetworkCredential]::new("", $secret)).Password
Remove-Variable secret
$env:OPENCODE_JUDGE_MODEL = "<model-id-from-your-OpenCode-Console>"
python -m evals.run_quality_eval --provider opencode --golden evals/golden_set-100-v1-archive.jsonl --answers evals/candidate_answers-heldout-88-after-parser-v1.jsonl --limit 12 --min-cases 12 --max-workers 1 --output evals/quality_results-opencode-pilot-12.json
```

The default base URL is OpenCode Console pay-as-you-go. For a Go API key, set `OPENCODE_BASE_URL` to `https://opencode.ai/inference/go/openai/v1`. Go does not include embeddings; use a separate Console key with `OPENCODE_EMBEDDING_API_KEY` for the default embedding endpoint if needed. `OPENCODE_BASE_URL`, `OPENCODE_EMBEDDING_BASE_URL`, and `OPENCODE_EMBEDDING_MODEL` can be overridden for other enabled endpoints/models. Do not use an OpenCode in-app-only free model through this Python provider; the external API rejects it.

### Evaluation through Google Gemini API

The `gemini` provider sends RAGAS and DeepEval judge calls through Google's OpenAI-compatible chat endpoint and RAGAS embeddings through Google's native Gemini embedding API. This avoids local model inference. The API key is loaded from the project-root `.env` file by `python-dotenv`; `.env` is ignored by Git. Never commit or share that file. Gemini free-tier availability and quotas depend on the model and Google account/project, and Google's free-tier data terms apply to prompts and contexts sent to the service.

1. Install the evaluation dependencies: `python -m pip install -e ".[eval]"`.
2. Put your Google AI Studio key in the project-root `.env` as `GEMINI_API_KEY=...`.
3. Set `GEMINI_JUDGE_MODEL` to a chat model enabled for your key. The default is `gemini-3.5-flash-lite`; change it if AI Studio does not show that model for your project.
4. The default embedding model is `gemini-embedding-001`. Override it with `GEMINI_EMBEDDING_MODEL` if needed.

The Gemini free-tier judge quota returned HTTP 429 at 15 generate requests per minute for this model/project. To avoid bursts, Gemini judge requests are spaced five seconds apart by default (about 12/minute); set `GEMINI_REQUEST_INTERVAL_SECONDS` higher if your AI Studio quota is lower. `--max-workers 1` is still recommended. The Gemini provider uses the native `gemini-embedding-001` endpoint because this project's OpenAI-compatible embedding endpoint returned HTTP 501 during the pilot.

Run a low-concurrency 12-case pilot:

```powershell
python -m evals.run_quality_eval --provider gemini --golden evals/golden_set-100-v1-archive.jsonl --answers evals/candidate_answers-score-improved-pilot-12.jsonl --min-cases 12 --max-workers 1 --output evals/quality_results-gemini-pilot-12.json
```

The judge and embedding models are both hosted, so this route does not start Ollama or load local inference models. Calls are sent to Google; check your current AI Studio quota and data terms before scoring.

## First quality pilot

A 12-case Ollama pilot ran on 2026-11-20. It was balanced between smoke and representative-500 answer sources. Results and the exact case IDs are in `quality_results-pilot-12.json`; the human-readable summary is `quality_pilot_12_summary.md`. Scores are exploratory, and this was a diagnostic pilot on an earlier cohort and is not the active 50-case release gate. To reproduce it, run:

```powershell
$env:OLLAMA_JUDGE_MODEL="qwen2.5:7b"
$env:OLLAMA_EMBEDDING_MODEL="nomic-embed-text"
python -m evals.run_quality_eval --golden evals/golden_set-100-v1-archive.jsonl --answers evals/candidate_answers-86-v1-archive.jsonl --limit 12 --min-cases 12 --output evals/quality_results-pilot-12.json
```

DeepEval telemetry is disabled by the runner so local evaluation does not attempt PostHog uploads.

## Current answer-generator pilot

`regenerate_pilot_answers.py` runs the current local answer generator against the same 12 questions and frozen contexts. It writes `candidate_answers-regenerated-pilot-12.jsonl`. Pass `--case-ids test-1001 test-1589 test-1925` to regenerate a focused subset. If `generation` is not installed in the active Python environment, set `PYTHONPATH=src` first. The initial regenerated answers were scored separately; see `quality_regenerated_pilot_12_summary.md` and `quality_results-regenerated-pilot-12.json`. Targeted post-fix answers are in `candidate_answers-verifier-fix-3.jsonl`; the 12-case scores above predate those fixes. This is a generation-path check, not a retrieval rerun or a calibrated release gate.

The full 12-case pilot was regenerated and rescored after the verifier fixes. See `candidate_answers-postfix-pilot-12.jsonl` and `quality_results-postfix-pilot-12.json`; the before/after comparison and remaining case issues are recorded in `quality_regenerated_pilot_12_summary.md`.

Focused follow-up answers for `test-848`, `test-33`, and `test-1578` are in `candidate_answers-fix-three.jsonl`. The UK context does not support the reference's SIA detail, so the answer is limited to the UK qualification and UK-law requirement present in retrieval. A focused score comparison that replaces only these three answers is in `quality_results-score-improved-pilot-12.json`; it is not a full regeneration of all 12 cases.

## Held-out 88-case answer analysis

To check whether the targeted answer fixes generalize beyond the 12-case pilot, the current generator produced answers for the other 88 records in the 100-case golden set using existing frozen contexts. The original pilot records were excluded. The run is in `candidate_answers-heldout-88-v1.jsonl`; three answers affected by a sentence-splitting bug were regenerated after the parser fix and merged into `candidate_answers-heldout-88-after-parser-v1.jsonl`.

The risk-enriched 24-case audit sample and its pre-parser-fix scores are documented in `heldout_88_analysis.md`. It intentionally includes answer-format and citation risks, so its scores are diagnostic and must not be interpreted as an unbiased estimate for the 88 cases. The paired three-case parser comparison is in `quality_results-parser-fix-3-before.json` and `quality_results-parser-fix-3-after.json`. No full 88-case quality score was computed, and the post-fix 24-case file has not been rescored.

The audit found that the specialized extraction branches added for three pilot questions did not fire on any of the 88 held-out questions. They therefore remain narrow case-pattern fixes; this run does not establish broad generalization. The parser fix addresses an independently identified abbreviation/sentence-boundary issue. See the analysis report for details and limitations.

## Fixed 50-case local quality evaluation

To keep local inference manageable, a seeded sample of exactly 50 cases was scored in five sequential batches of 10, with one worker. This is the current answer-quality evaluation scope; larger 100- or 500-case answer runs are not part of this run. The sample is balanced across `representative-500-v1` and `smoke-v1` (25 cases each), with its IDs and batch assignments frozen in `quality-sample-50-v1-manifest.json`.

The run used Ollama `qwen2.5:3b` as the judge and `nomic-embed-text` for embeddings. It measured RAGAS faithfulness and answer relevancy, plus DeepEval answer completeness. The case-weighted means are:

| Metric | Mean |
| --- | ---: |
| Faithfulness | 0.598 |
| Answer relevancy | 0.685 |
| Answer completeness | 0.162 |

Aggregate results and per-batch scores are in `quality_results-ollama-quality-sample-50-v1.json`; the five batch outputs are under `quality-sample-50-batches-v1/`. Context precision, context recall, and citation support were omitted to reduce local workload. These are exploratory LLM-judge estimates, not human-adjudicated quality rates. The run scored frozen answers against frozen contexts and did not rerun retrieval or answer generation. Do not compare its scores directly with results from another judge model.

### Context-grounded answer revision on the same 50 cases

After reviewing answer/context mismatches, 18 answers were revised using only each case's question and frozen retrieved passages; 32 answers were left unchanged. The revised answers were rescored in the same five batches with the same Ollama judge and metrics. Results are in `quality_results-ollama-quality-sample-50-v2-context-reviewed.json`, and the revised answer set is `candidate_answers-quality-sample-50-v2-context-reviewed.jsonl`.

| Metric | Original | Revised | Change |
| --- | ---: | ---: | ---: |
| Faithfulness | 0.598 | 0.604 | +0.006 |
| Answer relevancy | 0.685 | 0.728 | +0.043 |
| Answer completeness | 0.162 | 0.202 | +0.040 |

Answer relevancy is now above 0.70; faithfulness and completeness remain below it. The change is modest, and faithfulness dipped in some individual batches. Treat this as a development iteration on the same 50 cases, not independent confirmation: the answers were revised after inspecting the questions, contexts, and dataset references, so this is not a blind holdout and completeness may be biased toward the expected answers. Scores are still small-model LLM-judge estimates, and references may ask for facts absent from retrieved context. The three scores measure different properties and should not be combined into a single quality value.
