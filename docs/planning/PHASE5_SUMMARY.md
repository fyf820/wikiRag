# Phase 5 Summary: Retrieval and Answer Evaluation

This is a review-friendly record of the Phase 5 work, key decisions, evidence, and resume-safe claims. Phase 5 produced substantial evaluation results, but its newer P1 release-gate extension is **not complete**. Keep that distinction clear when describing the project.

## Executive summary

- Established a full-test retrieval baseline and compared hybrid RRF with a wider candidate pool and an optional cross-encoder reranker.
- Ran matched retrieval-only experiments on a frozen 500-question sample and audited all 500 dataset-provided relevance candidates with local-model assistance plus user decisions on disputed cases.
- Built reproducible staged answer-comparison tooling, including paste-ready online batches, JSONL validation, paired review files, and Ollama runs.
- Kept cross-encoder reranking opt-in. The retrieval lift was small and based on provisional/AI-assisted labels; the answer comparisons do not establish an answer-quality improvement.
- A 50-case RAGAS/DeepEval quality gate is wired into GitHub Actions and regenerates answers from PR generation code with frozen contexts. Scores and thresholds remain provisional.

## What was measured

### Retrieval baseline: full 2,399-question test split

The selected hybrid baseline combines dense retrieval and BM25 with Reciprocal Rank Fusion (RRF, constant 60). It achieved:

| Metric | Hybrid RRF |
| --- | ---: |
| Recall@5 | 96.00% |
| Recall@10 | 97.25% |
| MRR | 0.934974 |
| nDCG@10 | 0.944079 |

For comparison, dense-only Recall@10 was 93.58% and BM25-only Recall@10 was 96.17%. Hybrid RRF was retained as the default retrieval path.

### Retrieval comparison: frozen 500-question sample

| Method | Recall@10 | MRR | nDCG@10 | Top-10 coverage |
| --- | ---: | ---: | ---: | ---: |
| RRF50 | 97.0% | 0.9450 | 0.9506 | 485/500 |
| RRF200 | 97.4% | 0.9484 | 0.9544 | 486/500 |
| RRF200 + cross-encoder | 98.0% | 0.9677 | 0.9702 | 490/500 |

The cross-encoder recovered five RRF200 misses and lost one RRF200 hit in the recorded comparison. The sample’s source labels began as dataset-provided labels; the later audit used Ollama and assistant review, with user decisions on selected cases. The audit ended with 496 relevant sources, three cases lacking sufficient answer evidence, and one source that was relevant but had a reference mismatch. This is useful label review, but it is **not independent human adjudication**, so the retrieval metrics remain provisional.

**Decision:** keep reranking opt-in. The retrieval-only lift does not prove better answers, and one run had a 2,595.95-second latency outlier. Three later component-timed replays did not reproduce that outlier. Do not claim the reranker is promoted or that it improved answer quality.

### Answer-generation comparisons

The project generated paired answers against saved RRF200 and reranked contexts in staged cohorts (30, 100, and 370 cases). The runs used different providers/configurations across stages and should not be pooled into a single quality estimate.

The 30-case online comparison used the same question set for both arms. Four cases were later marked by the user as insufficient context; the user also marked test-1609 as partial for the reranked answer and test-46 as incomplete in both arms. For the remaining cases, provisional assistant counts were:

| Condition | Correct | Partial | Incorrect | Safe abstention |
| --- | ---: | ---: | ---: | ---: |
| RRF200 | 15 | 1 | 5 | 5 |
| RRF200 + reranker | 17 | 2 | 4 | 3 |

Only six cases received direct user adjudication; the other labels are provisional assistant judgments. These counts do not establish an answer-quality win.

The 370-case Ollama stage produced 740 answers. It recorded 22 A-only-answer and 23 B-only-answer cases, while the number of answered cases was almost identical (236/370 vs 237/370). An assistant review of selected disagreement and both-abstain samples found answer omissions, false abstentions, citation-verifier issues, and ambiguous dataset references. These were diagnostic reviews, not unbiased population estimates or independent human scoring.

### 50-case RAGAS and DeepEval pilot

The active golden set is fixed at 50 cases, balanced between the smoke and representative-500 sources. The original and context-reviewed answer runs used Ollama `qwen2.5:3b`, `nomic-embed-text`, and one worker. The three metrics scored across all 50 were:

| Metric | Original answers | Context-reviewed answers |
| --- | ---: | ---: |
| Faithfulness | 0.598 | 0.604 |
| Answer relevancy | 0.685 | 0.728 |
| Answer completeness | 0.162 | 0.202 |

The revision was made after inspecting the references, so it is a development iteration, not blind validation. A subsequent all-six-metric run on the first 10 cases yielded faithfulness 0.600, answer relevancy 0.683, context precision 0.425, context recall 1.000, citation support 0.200, and answer completeness 0.120. Its per-case judge reasons often contradicted the visible context, including on test-420, test-44, test-1012, and test-481. Treat those results as evidence that this small local judge is not calibrated well enough for thresholds; do not tune answers to chase its scores.

## Deliverables created

- Frozen 50-case golden set and matching baseline answers: [`evals/golden_set.jsonl`](../../evals/golden_set.jsonl), [`evals/candidate_answers.jsonl`](../../evals/candidate_answers.jsonl).
- RAGAS and DeepEval runner, six metric definitions, threshold pytest, and manual Ollama workflow: [`evals/run_quality_eval.py`](../../evals/run_quality_eval.py), [`evals/test_rag_quality.py`](../../evals/test_rag_quality.py), [workflow](../../.github/workflows/eval-gate.yml).
- Reproducible staged answer exports, validation, paired-review artifacts, and analysis in `data/eval/online/`, `data/eval/samples/`, and `data/eval/runs/`.
- Per-case six-metric diagnostic and readable comparison: [`result-batch-01-per-case.json`](../../evals/quality-sample-50-six-metrics-v1/result-batch-01-per-case.json), [`score-human-review-comparison-batch-01.md`](../../evals/quality-sample-50-six-metrics-v1/score-human-review-comparison-batch-01.md).

## Current status and limitations

| Area | Status |
| --- | --- |
| Hybrid RRF retrieval baseline | Complete for the full 2,399-question test split |
| 500-case retrieval comparison | Complete; provisional because labels were dataset-provided and the audit was AI-assisted |
| Reranker decision | Remains opt-in; no answer-quality promotion claim |
| Staged paired answer generation and selected review | Complete as descriptive diagnostics; provider/configuration and reviewer limitations apply |
| Fixed 50-case answer-quality sample | Established; source references/labels are not all independently verified |
| All six metrics on the full 50 cases | Not completed; the all-six run covered only the first 10 cases |
| Threshold validation | Not completed; 0.70 floors are provisional and the small judge produced contradictory explanations |
| PR-generated-answer quality gate | Partially completed; the workflow regenerates answers from PR generation code with frozen contexts, but retrieval is not regenerated and labels are provisional |

The deterministic provider-free CI checks are separate from the judge-based quality gate. Do not describe the gate as covering retrieval changes or as a production quality bar, or claim answer quality improved by a specific amount.

## Resume-ready wording

**Recommended project bullet:**

> Built a reproducible RAG evaluation workflow for a 2,399-question test corpus, measuring hybrid dense/BM25 retrieval with RRF and comparing it against cross-encoder reranking on a frozen 500-question sample; added staged answer-review tooling and a 50-case RAGAS/DeepEval pilot, and kept reranking opt-in after documenting label, judge-reliability, and latency limitations.

**Shorter version:**

> Evaluated hybrid RAG retrieval on 2,399 questions and ran a matched 500-case reranking study; built reproducible answer-review tooling and a resource-capped 50-case RAGAS/DeepEval pilot.

**Safe quantified claim:**

> On a 500-question retrieval sample, RRF200 plus a cross-encoder had provisional Recall@10 of 98.0%, versus 97.4% for RRF200; reranking remained opt-in because labels were not independently adjudicated and answer-quality gains were not established.

Avoid claims such as “improved answer accuracy,” “human-validated 500-case benchmark,” “production PR quality gate,” or “raised faithfulness to X.” The evidence does not support them.

## Key references

- [Detailed Phase 5 evaluation plan and run history](RETRIEVAL_AND_ANSWER_EVALUATION_PLAN.md)
- [Current project plan](PROJECT_PLAN.md)
- [500-case label audit summary](../../data/eval/runs/phase5-relevance-audit-500-v1-summary.md)
- [500-case RRF200 results](../../data/eval/runs/representative-500-v1-rrf200-20261116T024500Z-summary.json)
- [500-case reranked results](../../data/eval/runs/representative-500-v1-rerank200-20261116T031500Z-summary.json)
- [370-case staged answer analysis](../../data/eval/runs/phase5-answer-ab-v2-stage2-370-ollama-final-analysis.md)
- [50-case answer-quality summary](../../evals/README.md)
