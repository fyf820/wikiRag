# Retrieval and Answer Evaluation Plan

## Status

- Phase: historical retrieval/reranker evaluation complete; P1 50-case Eval Gate is in progress (updated 2026-11-24)
- Retrieval baseline: hybrid RRF complete on the full 2,399-question test split
- Answer generation MVP: complete with a five-case manual regression benchmark
- Fixed smoke run: completed on all 50 cases; retrieval labels remain provisional
- Online-answer reviews: provisional assistant reviews completed for baseline and reranked contexts; human confirmation remains pending
- Cross-encoder trial: improved provisional Recall@10 from 47/50 to 49/50; optional and not yet the default
- Reranked retrieval-only smoke run and online answer review: complete; reranker remains opt-in
- Representative 500-case retrieval: RRF50 baseline, RRF200 wider-pool control, and matched cross-encoder run complete; labels remain provisional
- Current decision (user, 2026-11-20): no further reranker evaluation is needed; keep reranking opt-in. Do not promote it or present the provisional comparison as a quality win. Stage 1/2 answer runs, selected assistant reviews, and the 500-case retrieval runs are recorded. The user initially chose to skip the remaining label audit, then requested a full audit. The assistant has now reviewed all 500 candidate documents, preserving user decisions for `test-2150`, `test-16`, and `test-2285`. The user resolved `test-1037` as insufficient answer evidence; no cases remain uncertain. See `data/eval/runs/phase5-relevance-human-adjudication-4-v1.jsonl`. This was an Ollama-assisted audit, not independent human adjudication. Broader answer/citation quality remains provisional. The `test-1329` latency spike did not reproduce in three component-timed reruns.
- Scope: measure retrieval evidence, answer quality, citation support, and sufficient-evidence behavior independently

## Active Phase 5 P1: resource-capped Eval Gate

The user selected a fixed 50-case answer-quality scope to protect laptop resources. Do not expand the active golden set or answer-quality runs to 100 or 500 cases. Earlier 100/370-case answer stages and 500-case retrieval experiments remain historical artifacts; they do not change the active P1 set size.

- Active golden set: `evals/golden_set.jsonl`, exactly 50 RAGAS-compatible records, with the IDs frozen in `evals/quality-sample-50-v1-manifest.json` (25 `smoke-v1`, 25 `representative-500-v1`). The former 100-case set is archived at `evals/golden_set-100-v1-archive.jsonl`.
- Active baseline answers: `evals/candidate_answers.jsonl`, exactly 50 cases. The prior 86-answer file is archived at `evals/candidate_answers-86-v1-archive.jsonl`.
- Frameworks: RAGAS is integrated for faithfulness, answer relevancy, context precision, and context recall. DeepEval GEval provides citation-support and answer-completeness metrics. The latest scored runs include only faithfulness, answer relevancy, and answer completeness; all six metrics still need a matched 50-case run.
- Current 50-case baseline means: faithfulness 0.598, answer relevancy 0.685, answer completeness 0.162. A context-reviewed iteration scored 0.604, 0.728, and 0.202. The revised answers were edited after references were inspected; treat the comparison as development-only, not blind validation. See `evals/quality_results-ollama-quality-sample-50-v1.json`, `evals/quality_results-ollama-quality-sample-50-v2-context-reviewed.json`, and `evals/quality-sample-50-v2-review.md`.
- `evals/test_rag_quality.py` requires 50 cases and checks provisional baseline-relative thresholds. The GitHub Actions workflow runs on PR/push and regenerates the 50 answers from PR generation code with frozen contexts. Retrieval contexts are still frozen, labels remain provisional, and the report is not yet uploaded as an artifact.
- P1 completion requires scoring all four RAGAS metrics and both GEval metrics on the same 50 cases; storing per-case results; validating floors against human-reviewed results; running the changed RAG answer path on PRs with the fixed 50 contexts; uploading the report; and demonstrating the requested red/green prompt fault-injection check. Keep CI inference on a GitHub runner with one worker, not on the developer laptop. Do not claim the release gate is complete until the PR run demonstrably responds to a grounding-prompt regression.
- README evidence should include a Baseline vs Current answer-quality table and categorized sample failures (retrieval miss, answer omission, unsupported claim/citation, abstention, or evaluator uncertainty), alongside model and sample-size limitations.

## Phase 5 progress update (2026-11-16)

- Created `data/eval/samples/phase5-relevance-audit-queue-v1.jsonl` with the 18 cases where retrieval methods disagree or all three miss the provisional relevant document in top 10. It includes full source-document text, the question, expected answer for reviewer use, each method's top-10 document IDs, and provisional document ranks. A provisional assistant audit finds 17 labels relevant and 1 uncertain; no independent human adjudication has been recorded.
- Created `data/eval/samples/phase5-answer-review-v1.json` and its separate provisional relevance-label file. The 30-case set includes all 5 reranker recoveries and its 1 loss versus RRF200, all 3 additional RRF200 recoveries versus RRF50, all 9 top-10 misses shared by the methods, and 12 cases retrieved by all methods (11 seeded cases plus the latency outlier `test-1329`).
- Generated answers for those 30 cases from the saved reranked contexts, with Ollama `qwen2.5:7b` at temperature 0. The generator received only each question and its saved context; expected answers were retained only in the output records for later correctness review. Results are in `data/eval/runs/phase5-answer-review-v1-rerank200-ollama-20261116T120000Z-answers.jsonl` and the matching summary. All 30 generations completed. Mean generation latency was 20.55 seconds. Automated screening flagged 1 case with invalid citation IDs and 24 with citations removed by the source-support verifier; these are review leads, not adjudicated citation-precision results. Human answer review remains pending.
- Added a clearly provisional assistant first pass in `data/eval/runs/phase5-answer-review-v1-rerank200-ollama-20261116T120000Z-provisional-review.jsonl` and its summary: 3 likely correct, 3 partial (one uncertain), 2 incorrect, and 22 abstentions. Of those abstentions, 14 had a dataset-labelled relevant document in generation context; 8 followed a context miss. Two context-miss answers were incorrect and cited unrelated passages. This pass is not independent human adjudication; final grounding and citation support remain pending human review.
- The reranked 500-case retrieval run's largest latency was `test-1329` at 2,595.95 seconds; median was 10.67 seconds and the next-largest case was 46.87 seconds. Recorded time combines dense retrieval, BM25, fusion, reranking, and context expansion, so the cause is not identified. `src/evaluation/run_smoke_evaluation.py` now records those component timings separately for future runs. Replay is currently blocked: the available Python is 32-bit and lacks PyTorch and `sentence-transformers`; attempting to provision a 64-bit Python was blocked by network access restrictions.
- Prepared a matched online answer comparison under `data/eval/online/phase5-answer-ab-v1/`. It has 30 cases per condition, split into 10 paste-ready batches of 3: Condition A uses saved RRF200 contexts and Condition B uses saved RRF200-plus-cross-encoder contexts. Each prompt file includes answer instructions and requests JSONL output with `case_id` and `answer`; prompts omit references, relevance labels, source document IDs, and the retrieval-method name. `README.md` explains the workflow and asks the operator to use the same online model/settings for both conditions. Export can be reproduced with `scripts/export_phase5_online_answer_ab.py`.
- Added `scripts/validate_phase5_online_answer_ab.py` to validate returned JSONL coverage, duplicate/unknown IDs, and citation IDs, then create a local paired-review file with references and contexts for human scoring. It does not judge semantic citation support or answer correctness. The returned outputs are summarized in the next bullet.
- Online outputs were returned in the package root and validated: 30 unique IDs per condition, in sample order, with no structurally invalid citation IDs. The paired contexts and per-case review are in `data/eval/runs/phase5-answer-ab-v1-online-20261117T040906Z-paired-review.jsonl` and `data/eval/runs/phase5-answer-ab-v1-online-20261117T040906Z-provisional-review.jsonl`; counts and caveats are in the matching `-provisional-review-summary.json`. The user reported `Nemotron 3.5 Super VL Free`; provider and generation settings were not specified for this run. The provisional assistant review found 15 likely correct, 1 partial, 9 incorrect, and 5 safe abstentions for RRF200; reranked answers had 17 likely correct, 2 partial, 7 incorrect, and 4 safe abstentions. Semantic citation support was assessed separately: all citation IDs resolve, but RRF200 had three correct answers with unsupported citations, and both arms included citations that supported unrelated claims. Reranked contexts included the dataset-labeled source in 20/30 cases versus 16/30 for RRF200; answers cited that labeled source in 19 versus 12 cases. These assessments are provisional assistant judgments, not independent human adjudication; labels remain unverified and neither promotion nor expansion to all 500 is justified yet.
- Keep reranking opt-in. A focused assistant second-pass review of 12 flagged answer cases is recorded in `data/eval/runs/phase5-answer-ab-v1-online-20261117T040906Z-second-pass-review.jsonl` and its summary. The user then human-adjudicated six flagged cases: `test-362`, `test-2150`, `test-523`, and `test-1561` are insufficient-context/unscorable; `test-1609` is partial for reranked B while A remains incorrect/off-source; and `test-46` is incomplete in both conditions. The adjudication ledger is `data/eval/runs/phase5-answer-ab-v1-online-20261117T040906Z-human-adjudication.jsonl`. Excluding the four insufficient-context cases leaves 26 cases, with still-provisional assistant outcome counts A 15 correct/1 partial/5 incorrect/5 safe abstentions and B 17 correct/2 partial/4 incorrect/3 safe abstentions. Broader human confirmation, label audit, and review of remaining disputed cases remain outstanding. Next, complete those checks, then replay `test-1329` with component timings after restoring the project retrieval dependency. Decide on promotion or expansion to all 500 only after that evidence is available.

- The 100-case answer stage was completed locally with Ollama `qwen2.5:7b` at temperature 0. Each case/condition used a separate call, with no reference answers in the prompt. Results are in `data/eval/online/phase5-answer-ab-v2-stage1-100-ollama/`; the paired review and summary are `data/eval/runs/phase5-answer-ab-v2-stage1-100-ollama-online-20261118T110820Z-paired-review.jsonl` and `...-summary.json`. An initial, explicitly provisional analysis is `data/eval/runs/phase5-answer-ab-v2-stage1-100-ollama-initial-analysis.md`. Both arms answered (rather than abstained) on 27/100 cases, both abstained on 59/100, and there were 7 A-only and 7 B-only answer cases; exact answer text matched in 70/100. Invalid citation IDs were zero, while the project verifier flagged unsupported citations in 155/200 calls. These automated counts are not human answer/citation scores. Median end-to-end answer-pipeline latency was 6.12 seconds and maximum was 125.08 seconds; timings include semantic citation-verifier calls. The two >120-second calls were for `test-1881`; `test-1529` also took about 95â€“106 seconds. Review the 14 answer/abstention disagreements and a small stratified control sample before deciding on reranker promotion or expanding to all 500.
- A focused assistant provisional audit of all 14 answer/abstention disagreements is recorded in `data/eval/runs/phase5-answer-ab-v2-stage1-100-ollama-discordant-provisional-review.jsonl` and its summary. Every case has the on-topic, dataset-marked relevant source at rank 1 in both conditions. Among the answer-producing arm for each case, 8 answers were provisionally correct and 6 partial (none judged clearly incorrect); A and B each produced 4 provisionally correct and 3 partial answers, while the other arm abstained. This points primarily to answer-generation/verifier variability and incomplete answers, not a retrieval-coverage difference. For example, `test-326` does not name the other parties who contributed the linked-site materials, and `test-683` may conflate four RBIs with runs scored. These are assistant judgments only; human adjudication remains pending. A small stratified control review is still needed before any promotion or 500-case expansion decision.
- Ran a fixed-context Ollama repeatability diagnostic on four previously abstaining cases, recording two raw generations per case and three verifier passes per raw answer. Raw answers matched within the repeats for all four, and verifier results were identical across all repeated passes on each raw answer. The clearest failure was citation placement: for `test-1395` and `test-1707`, `claim. [1]` formatting was split at punctuation before citation parsing, so the verifier dropped a passage-supported claim as uncited. For `test-1658`, the model cites `[3]` instead of the relevant `[1]`, which the verifier correctly rejects. `test-683` replay retained an answer although the original paired output abstained; original raw text was not saved, so the stage causing this discrepancy is unknown. Full records and analysis are in `data/eval/runs/phase5-answer-ab-v2-stage1-100-ollama-repeatability-20261118.jsonl`, `...-summary.json`, and `...-analysis.md`; runner: `scripts/diagnose_phase5_ollama_repeatability.py`. The four-case diagnostic is not an aggregate quality estimate. Updated `src/generation/answer_generator.py` to associate citation markers following sentence punctuation with the preceding claim during support checking. Replayed saved raw strings through the post-fix checker: `test-1395` and `test-1707` now retain their supported claims, `test-1658` remains rejected for citing passage `[3]` instead of `[1]`, and `test-683` retains supported claims while dropping an unsupported extra claim. The full verifier accepted `test-1395` and `test-1707` after the fix. Results are in `data/eval/runs/phase5-answer-ab-v2-stage1-100-ollama-postfix-check-20261118.json` and `...-semantic-check-20261118.json`. No post-fix answer-generation rerun has been recorded.
- Stage 2 is complete: all 740 isolated generations are saved for the 370 cases remaining after the earlier 30-case and Stage 1 100-case reviews. It used Ollama `qwen2.5:7b` at temperature 0 and the updated citation verifier. Manifest: `data/eval/samples/phase5-answer-review-v2-stage2-370.json`; outputs/run notes: `data/eval/online/phase5-answer-ab-v2-stage2-370-ollama/`. Three rows (`test-1288` B and both `test-2099` arms) were recovered by replaying saved raw answers through the citation verifier with `num_predict=64` and `repeat_penalty=1.1`, after Ollama's default verifier call hit its token-repeat limit. The recovered `test-1288` B answer retained only one bullet and is incomplete. Historical errors are retained in `generation-errors.jsonl`; timeout cases `test-497` and `test-844` succeeded on retry. Keep this stage separate from the pre-fix Stage 1 comparison.
- Final descriptive analysis of all 370 Stage 2 pairs is in `data/eval/runs/phase5-answer-ab-v2-stage2-370-ollama-final-analysis.md` and `.json`; the 45 corrected answer/abstention disagreements are in `...-disagreement-queue.jsonl`. A answered on 236/370 and B on 237/370; the paired JSONL has 22 A-only-answer and 23 B-only-answer cases. Among these 45 disagreements, relevant-source rank was the same in 26; the answering condition ranked it higher in 13 and lower in 6; it was rank 1 in both conditions in 21 cases. Overall, the reranked context placed that passage at rank 1 in 369/370 versus 358/370 for A, but labels remain unverified. A provisional assistant review of all 45 answer-producing responses is now recorded in `data/eval/runs/phase5-answer-ab-v2-stage2-370-ollama-disagreement-assistant-review.md` and `.jsonl`: 23 likely correct, 15 partial/qualified, 3 incomplete, and 4 incorrect. By arm, A had 12 likely correct and B had 11; this selected comparison does not establish an answer-quality win.
- A stratified 20-case sample from the 111 both-abstain cases was reviewed against actual saved contexts in `data/eval/runs/phase5-answer-ab-v2-stage2-370-ollama-both-abstain-20-review.md` and `.jsonl`. Assistant review found 19 likely false abstentions and 1 ambiguous source/reference. The relevant document was actually included in both conditions in all 20 cases, including five ranked 11th; rank greater than 10 does not mean absent from generation context. This sample is descriptive, not a population estimate. The separate screen of the whole 111-case set remains only a retrieval-presence screen, not an answerability adjudication.
- The initial seven-case uncertainty list was resolved in `data/eval/runs/phase5-answer-ab-v2-stage2-370-ollama-uncertain-cases.md`: `test-1001` and `test-105` were answerable from complete contexts despite abstentions; `test-624` and `test-1116` were both-answer records mistakenly queued; `test-540` B is partial with a weakly supported second claim; `test-743` has a poll-date mismatch (figures are from 2014, question says 2011); `test-2285` remains inherently ambiguous because the discussion is split. Repair `test-743` and `test-2285` labels/questions before using them for answer-quality metrics.
- A seeded 20-case both-answer sample was created and assistant-reviewed in `data/eval/samples/phase5-answer-review-v2-stage2-both-answer-20.jsonl` and `data/eval/runs/phase5-answer-ab-v2-stage2-370-ollama-both-answer-20-assistant-review.md`/`.jsonl`. It contains 10 exact-text agreement cases and 10 differing-answer cases, including recovered `test-2099`. Each arm had 10 likely-correct answers; several were incomplete or partial, and neither arm shows a clear advantage in this selected sample. Citation IDs resolved structurally, but semantic support was not fully adjudicated. Per-case semantic-verifier warnings were not preserved in the run artifacts, so the sample could not be stratified by them. This is assistant review, not human adjudication.
- The 20-case both-abstain sample review is recorded in `data/eval/runs/phase5-answer-ab-v2-stage2-370-ollama-both-abstain-20-review.md`/`.jsonl`: 19 likely false abstentions and one ambiguous/flawed reference, with relevant documents in both model contexts for all 20. This selected sample is descriptive only.
- Completed a focused assistant audit of the 18-case relevance queue in `data/eval/runs/phase5-relevance-label-audit-18-assistant-review.md` and `.jsonl`. The user confirmed `test-2150` as relevant (interpreting “unbigous” as “unambiguous”).
- Two seeded random 50-case relevance audits were assistant-reviewed (`20261120` and `20261121`), alongside the targeted queue. The combined ledger covers 118/500 cases: 117 relevant and one insufficient-answer-evidence case (`test-16`). The user confirmed `test-16` as insufficient evidence and `test-2285` as a source that argues both sides; keep its document label relevant but revise the expected answer. Details are in `data/eval/runs/phase5-relevance-label-audit-118-assistant-review.md`.
- Human decisions are recorded in `data/eval/runs/phase5-relevance-human-adjudication-3-v1.jsonl`; the worksheet is `data/eval/samples/phase5-relevance-human-review-3-v1.jsonl`. The original dataset label file was not changed.
- Phase 5 is closed at the user-approved scope. No further relevance-label audit, reranker evaluation, or case clarification is planned. Preserve the documented limitations: 382 relevance labels were left unaudited, assistant answer-quality reviews are provisional, and reranking remains opt-in.
- The three recovered answers are documented in `data/eval/runs/phase5-answer-ab-v2-stage2-ollama-verifier-recovery-20261119.jsonl`. The original diagnosis showed the HTTP 500 arose in semantic citation verification, with Ollama reporting `prediction aborted, token repeat limit reached`; `test-2099` failed on the same 72-inch cord-and-plug claim in both arms. Diagnostic records: `data/eval/runs/phase5-answer-ab-v2-stage2-ollama-failed-case-diagnostic-20261119.jsonl` and `...-http500-diagnosis.md`; runner: `scripts/diagnose_phase5_ollama_failed_cases.py`. The verifier replay used bounded/repetition-penalized settings and the run metadata discloses the recovery.
- Earlier paste-batch results in `data/eval/online/phase5-answer-ab-v2-stage1-100/` were generated with chat reuse and showed cross-case carryover. Keep those files for provenance, but exclude them from answer-quality comparisons. The Ollama run above is the isolated replacement comparison.

- Investigated the historical `test-1329` 2,595.95-second retrieval outlier using the new per-component timing instrumentation. On 64-bit Python 3.12.2 with cached models in offline mode, three reranker replays took 6.61?7.23 seconds total; the cross-encoder took 6.55?7.15 seconds of each run. RRF200 took 0.23 seconds. The historical second-slowest case `test-319` replayed in 7.13 seconds. The old 500-case record contains only total latency, so the original event's cause is unknown and the extreme latency did not recur. Detailed findings and run artifacts are in `docs/planning/PHASE5_LATENCY_OUTLIER_DIAGNOSTIC.md` and `data/eval/runs/phase5-latency-*20261117*`. Continue recording component timing; no full 500-case retrieval replay is needed unless extreme spikes recur.


## Ollama RAGAS/DeepEval pilot (2026-11-20)

- A deterministic 12-case pilot balanced across smoke-v1 and representative-500-v1 completed with local `qwen2.5:7b` judging and `nomic-embed-text` embeddings. Scores: faithfulness 0.683, answer relevancy 0.631, context precision 0.771, context recall 0.792, citation support 0.600, and answer completeness 0.383. Exact case IDs and limitations are in `evals/quality_results-pilot-12.json` and `evals/quality_pilot_12_summary.md`.
- A full 86-answer run was attempted but stopped after 64/344 RAGAS metric calls in about 38 minutes because local judge calls were taking tens of seconds to over a minute each. No aggregate results were written for that incomplete run.
- Treat the pilot metrics as exploratory only: 12 cases do not calibrate score thresholds, and the LLM judge has not been independently validated.

## Full representative-500 relevance audit (latest update)

- All 500 candidate source documents were reviewed against their questions. The original dataset relevance file was left unchanged.
- Final dispositions after the user resolved `test-1037`: 496 relevant, 3 insufficient answer evidence, and 1 relevant source with a reference mismatch (`test-2285`, per user); no uncertainty remains.
- The audit reused the existing 118-case review and three user decisions, then used local Ollama Qwen2.5 7B for the remaining cases, followed by a source-text second pass for uncertain cases.
- Full ledger: `data/eval/runs/phase5-relevance-audit-500-v1-assistant-review.jsonl`; uncertainty record (empty after user review): `data/eval/runs/phase5-relevance-audit-500-v1-uncertain.md`; summary: `data/eval/runs/phase5-relevance-audit-500-v1-summary.md`.
- These are assistant judgments, not independent human labels. Treat retrieval metrics as provisional because the remaining 497 dispositions are assistant judgments rather than independent human adjudications.

## Objective

Determine whether retrieval or answer generation is the bottleneck and produce reproducible quality measurements for the selected hybrid RRF configuration.

The evaluation has three separate stages:

1. Retrieve source candidates for each question.
2. Generate an answer from the retrieved evidence.
3. Judge answer and citation quality independently.

A failed end-to-end answer is not automatically a retrieval failure. Each stage must expose the reason it failed.

## Evaluation datasets

Start with a deterministic representative sample drawn from the existing test split.

### Phase 1: smoke and development sample

- Use a fixed 50-question smoke set for initial calibration; if coverage requires more cases, record the expanded case list as a new versioned sample rather than silently changing the set.
- The frozen case IDs are stored in `data/eval/samples/smoke-v1.json`; load these IDs from the existing test-evaluation file rather than copying or resampling the cases.
- Provisional source-document relevance judgments are stored separately in `data/eval/samples/smoke-v1-relevance.json`. Confirm all judgments and resolve uncertain cases before using the labels in metric comparisons.
- Include source documents and question types that exercise:
  - Direct factual questions
  - Multi-part questions
  - Entity or person lists
  - Numeric answers
  - Questions requiring multiple claims
- Include all five manual regression cases.
- Exercise insufficient-evidence behavior with the separate controlled fixture in `data/eval/samples/insufficient-evidence-v1.json`. It is an answer-generation check only and is excluded from the 50 test-split cases, retrieval metrics, and human-calibration count.

### Phase 2: representative evaluation sample

- Target: 500 questions
- Use a fixed random seed and stratified or deterministic sampling recorded in configuration.
- Preserve source split and question identifiers.
- Keep a separate, immutable copy of the sampled case IDs.

### Phase 3: full evaluation

- Run the complete test split where cost and runtime permit.
- Repeat only the five-case regression benchmark for frequent iteration unless the sample is intentionally repeated.

Evaluation IDs, dataset split, sampling seed, model, provider, prompt version, retrieval configuration, and timestamp must be recorded for every run.

## Inputs and outputs

Each question should produce:

```text
Question
Expected answer
Relevant document IDs
Retrieved chunk IDs and document IDs
Retrieved ranks and scores
Selected generation contexts
Generated answer and citations
Automated metrics
Human judgments
Failure category
```

Store machine-readable run summaries separately from human-review records:

```text
data/eval/runs/<run-id>-retrieval.jsonl
data/eval/runs/<run-id>-answers.jsonl
data/eval/runs/<run-id>-summary.json
```

Do not overwrite the original reference evaluation or the manual regression records.

## Retrieval metrics

Use document-level metrics as the primary retrieval measurements:

- Recall@5
- Recall@10
- MRR
- Precision@5
- Precision@10
- nDCG@10

Create and version document-level relevance judgments for every evaluation case before comparing configurations. Relevance means that the document contains evidence needed to answer the question, not merely that it is topically related. Use binary relevance for Recall, Precision, and MRR; use graded relevance only when assessors can consistently distinguish evidence usefulness, and record the grade rubric for nDCG. Rank unique documents in their first-retrieved order for document-level metrics; do not count multiple chunks from one document as multiple retrieved documents. Define metric denominators explicitly: cases with no judged-relevant documents are excluded from relevance-based aggregate metrics and reported separately, while missing retrieval results count as misses for cases that do have judged-relevant documents. Report the number of included, excluded, and unjudged cases with every aggregate.

Also record evidence-level measurements:

- Relevant document rank
- Relevant evidence present in the retrieval candidate window, for example top 50
- Relevant evidence present in the final generation context
- Number of relevant source documents included
- Context length and number of selected chunks
- Whether the answer evidence was in a lower-ranked document than rank 1

Failure groups:

- Evidence absent from the candidate window
- Evidence present in candidates but omitted from final results
- Relevant document present but useful chunk absent or ranked too low
- Relevant document selected but context truncated
- Relevant documents selected but merged incorrectly

The retrieval classifier must distinguish index coverage failures from ranking failures. This is needed before adding reranking.

## Answer metrics

Segment each answer into discrete, question-relevant factual claims before claim-level support scoring. Retain the claim text and its citation mapping. For each claim, record support as `supported`, `contradicted`, `unsupported`, or `uncertain`; use `not_applicable` only when the claim is not factual or cannot reasonably be checked against the supplied passages. A claim is supported only when the supplied passages entail it, not merely when they are topically similar. Derive groundedness, faithfulness, and citation precision/recall from the claim-level judgments, and report both per-case results and the aggregation rule (claim-micro and question-macro results where applicable). Do not silently drop uncertain or not-applicable judgments; report their counts.

For each generated answer, measure:

- **Answer correctness:** semantic agreement with the expected answer, including required multi-part items.
- **Groundedness:** claims are supported by the supplied source passages.
- **Faithfulness:** the answer does not add unsupported or contradicted information beyond the supplied evidence.
- **Citation precision:** cited passages support their attached claims.
- **Citation recall:** supported claims in the answer receive citations.
- **Completeness:** all items explicitly requested by the question are present.
- **Invalid citations:** citation IDs do not exist in the generated context or refer to unrelated chunks.
- **Insufficient-evidence behavior:** abstention is used when the evidence is insufficient, and not used when the evidence is sufficient.
- **Answer length and latency:** detect unusually short, verbose, truncated, or slow responses.

A claim is evaluated with passage-level support, not only passage proximity. Automated metrics should expose uncertain or unverifiable decisions instead of presenting them as confirmed fact.

## Evaluation methods

### Automated checks

Automated checks should use reproducible rules before model-based checks:

- Citation ID parsing and source mapping
- Reject factual claims with missing or unsupported citations; remove citation markers from abstentions and report invalid versus unsupported citation IDs separately
- Check that cited claims answer the question, not only that they appear somewhere in a noisy retrieved document
- Return an explicit uncited abstention if claim validation removes the entire answer
- Empty or malformed answer detection
- Expected-answer token/normalization checks
- Numeric item-count detection
- Named-entity presence checks
- Lexical claim overlap checks
- Unsupported-detail detection

Automated checks are useful for regression but not sufficient for semantic correctness.

### Ollama model-based checks

The generation model can also judge individual claims or the complete answer, but the judge must:

- Receive the question, expected answer or reference labels, candidate answer, and supporting passages separately
- Require structured JSON output
- Reject malformed output explicitly
- Request Ollama JSON mode for claim verification and recover only an unambiguous boolean if a truncated explanation makes the JSON invalid
- Report uncertainty or abstention
- Use a fixed temperature of zero for reproducibility

The judge should validate support, not infer missing evidence. Judge disagreement and malformed output must be retained in the run rather than silently collapsed.

Keep correctness and evidence-support judging logically separate. The expected answer/reference labels may be supplied to the correctness judge only. Groundedness, faithfulness, and citation-support judgments must use the question, generated answer, citations, and retrieved passages without the expected answer; references must never be passed as generation context. Record the judge input fields so this separation can be audited.

### Online-model smoke run

When local Ollama generation is too slow, export the fixed retrieval contexts and generation prompts for manual online-model evaluation:

```powershell
py -3.12 -m evaluation.export_online_smoke_inputs
```

The exporter creates a ZIP of five-case prompt batches under `data/eval/online/` and a separate local answer-key JSONL. Upload only the ZIP batches, never the answer key. The bundle contains question IDs, exact system/user prompts, and context provenance; it excludes expected answers and relevance labels. Record the provider, exact model/version, date, and settings with returned answers. This evaluates the selected online model on the same retrieved contexts and prompt, but does not reproduce local Ollama claim verification or guarantee identical outputs. Check the provider's data policy before uploading any corpus; this benchmark source is public, but private corpora must not be sent without authorization.

#### Smoke review results (2026-11-14)

- The 50 returned answers were compared with the local answer key and the fixed generation contexts. The provisional content assessment was 41 pass, 5 partial, and 4 fail; per-case notes are in `data/eval/online/smoke-v1-online-review-20261114.jsonl`, with counts and scope in the corresponding `-summary.json`.
- Relevant evidence was absent from the generation context for `test-312`, `test-60`, and `test-971`. The first two answers abstained; `test-971` instead answered from an unrelated dental listing.
- Other notable issues: incomplete answers for `test-2058`, `test-2096`, `test-420`, `test-685`, and `test-2257`; wrong citation attribution in `test-481`, `test-161`, and `test-1898`; and an off-topic IAM/GDPR answer for `test-1972` despite the relevant document being present in context.
- The provider/model/settings were not supplied. This first-pass assessment is not independent human adjudication and is not an exhaustive claim-by-claim citation audit; confirm judgments and capture model provenance before using it as a calibrated benchmark.

#### Repeat online test using the original baseline bundle (2026-11-15)

- `data/eval/online/results/all-results.json` contains 50 unique question IDs in the expected order. Compared with `smoke-v1-online-answers-20261114.jsonl`, 49 answers changed and `test-1310` was unchanged; citation-marker sequences changed for 35 cases. The mean normalized text similarity was 0.427. The result file contains no provider, model/version, or generation settings, so the cause of the output changes cannot be attributed.
- This test reused `smoke-v1-online-inputs-smoke-v1-20261110T041515Z.zip`; it therefore does not evaluate the reranked contexts or the updated prompt in the newer bundle.
- First-pass improvements include added missing detail for `test-2058`, more on-topic evidence for `test-1972`, and corrected passage citations for `test-481`, `test-161`, and `test-1898`. `test-420` now includes A-Con but also adds Sugar Bear, whose status as a main character should be reviewed.
- Important regression: `test-60` changed from abstaining to answering with three decorative items drawn from unrelated document `test-2378-0` via citation `[7]`; the relevant `test-60-0` source was not in the old context. `test-971` still cites an unrelated dental listing and claims specialties that the cited passage does not list. `test-2096` still does not provide three distinct plotlines, and `test-312` still cannot support three diseases.
- The saved answers for `test-1778`, `test-685`, `test-1589`, and `test-1858` contain visible mojibake around punctuation. Citation IDs resolve to supplied contexts, but the result-folder validation scripts check ID order and citation-number ranges, not semantic support. This comparison is a first pass, not a new 50-case human or claim-by-claim adjudication.

#### Online test using reranked contexts (2026-11-15)

- The uploaded results contain all 50 unique smoke IDs in manifest order and match the reranked run's declared source bundle. The user reported Kilo Gateway (NVIDIA), model `nvidia/nemotron-3.5-super-vl:free`; temperature, top-p, and max-token settings were not disclosed.
- The provisional first-pass content review is 42 pass, 7 partial, and 1 fail. Detailed per-case notes are in `data/eval/online/smoke-v1-online-review-rerank-20261115.jsonl`; counts, provenance, coverage, and limitations are in its summary JSON. This is not human-adjudicated or exhaustive claim-level scoring.
- Retrieval coverage is 50/50 in the candidate pool and 49/50 in top 10 and generation context; `test-60` remains the only retrieval miss. The answer appropriately does not invent the household items, unlike the previous attempt, but cites an unrelated wine passage and is counted as a failure.
- `test-312` now gives the expected ASD, Parkinson's disease, and Alzheimer disease from the recovered target document. `test-971` now gives supported menu specialties from its recovered target document, fixing the previous unrelated-dental answer.
- Remaining answer issues include incomplete responses for `test-2058`, `test-2096`, `test-420`, `test-1589`, `test-685`, and `test-2218`; `test-1972` has relevant security material but cites unrelated documents for its main data-security claims. Citation IDs all resolve, but two cases (`test-60`, `test-1972`) do not cite the relevant target document.
- Compared with `data/eval/online/results/all-results.json` from the prior attempt, 49 answers changed, one was text-identical, and 26 cases changed citation-number sequences; normalized text similarity averaged 0.462. The prior file lacks provider/model metadata, so this is not a controlled same-model comparison. The new bundle fixes `test-312` and `test-971`; `test-60` is safer but still mis-cited; `test-2058` regresses by omitting whereabouts detail that the prior answer had.
- The remaining 50-set issues do not currently justify more case-specific tuning: six partials are distinct completeness misses, one (`test-1972`) is answer/citation relevance, and the sole retrieval miss (`test-60`) is a safe abstention with an irrelevant citation. Keep these cases in the fixed regression set and check whether the same failure patterns recur in a larger sample.
- Recommended next evaluation: compare retrieval-only configurations on the frozen 500-case sample before expanding online generation. This comparison is now complete. Given the remaining unverified relevance labels and answer-generation review cost, audit the labels and first run answer evaluation on a stratified subset of the 500 cases; expand only if it reveals recurring issues.

#### Representative 500-case retrieval comparison (2026-11-16)

- The frozen `representative-500-v1` sample contains 500 test questions, excludes the fixed smoke set, and uses the seed recorded in its manifest. Its relevance labels are copied from source-dataset document IDs and remain unverified; treat all reported metrics as provisional.
- The hybrid RRF50 run (`representative-500-v1-rrf50-20261115T145500Z`) measured Recall@5 0.962, Recall@10 0.970, MRR 0.9450, and nDCG@10 0.9506. Candidate and top-10/context coverage were 489/500 and 485/500; mean retrieval latency was 0.1215 seconds per case.
- The matched RRF200 control (`representative-500-v1-rrf200-20261116T024500Z`) measured Recall@5 0.970, Recall@10 0.974, MRR 0.9484, and nDCG@10 0.9544. Candidate and top-10/context coverage were 496/500 and 486/500; mean retrieval latency was 0.1079 seconds per case.
- Increasing the candidate pool therefore yielded only a small net top-10 gain (one additional covered case): it recovered three RRF50 misses but lost two previously covered cases. The change is not by itself evidence for making the larger pool the default.
- The matched reranker run (`representative-500-v1-rerank200-20261116T031500Z`) uses candidate count 200 and `cross-encoder/ms-marco-MiniLM-L-6-v2`. It measured Recall@5 0.976, Recall@10 0.980, MRR 0.9677, and nDCG@10 0.9702; candidate and top-10/context coverage were 498/500 and 490/500.
- Across the same 500 IDs, reranking raised top-10 coverage by five cases over RRF200 (490 vs. 486) and by five over RRF50 (490 vs. 485), while recovering five RRF200 misses and losing one previously covered case. RRF200 alone added only one net top-10 case over RRF50. These results favor reranking on retrieval quality, but do not establish answer quality or justify a default change without checking the provisional labels and operational latency.
- Reranker mean retrieval latency was 17.60 seconds per case and median latency was 10.67 seconds. One case (`test-1329`) was recorded at 2,595.95 seconds; excluding that single observation descriptively gives a 12.43-second mean, but the reported mean should not be treated as representative until the outlier's cause is understood.
- Recommended next: audit a sample of the source-provided relevance labels, then evaluate answers on a stratified subset that includes reranker-recovered cases, cases lost by reranking, misses, and cases retrieved by every configuration. Keep the existing 50-case smoke set as the regression suite. Do not generate or review all 500 answers yet; the retrieval labels are unverified and the marginal retrieval gain should first be checked against answer/citation quality.

#### Cross-encoder retrieval trial (2026-11-14)

- The three top-10 retrieval misses were confirmed to have answer-bearing chunks in the index. Increasing the hybrid candidate count and changing simple RRF constants/weights did not recover them.
- The reranked retrieval-only run is `smoke-v1-rerank-20261114T230000Z`, using the union of each retriever's top 200 chunks and `cross-encoder/ms-marco-MiniLM-L-6-v2`. On the same provisional 50-case labels, Recall@5/10 is 0.98 (49/50), MRR is 0.9556, and nDCG@10 is 0.9612, compared with baseline Recall@5 0.92, Recall@10 0.94, MRR 0.845, and nDCG@10 0.8682.
- Candidate coverage is 50/50 and generation-context coverage is 49/50. The reranker recovered `test-312` at document rank 1 and `test-971` at rank 2. `test-60` remains at rank 33 and is not in the generation context.
- Mean retrieval latency was 12.81 seconds per case (about 10.7 minutes for 50 cases) on this Windows machine. This is a meaningful smoke-set improvement but is not broad validation: the labels remain provisional, one failure remains, and the result may be sample-specific. The reranker is therefore opt-in, not the default retrieval path.
- The online bundle `data/eval/online/smoke-v1-online-inputs-smoke-v1-rerank-20261114T230000Z.zip` contains 50 unique cases in ten five-case batches, with no expected-answer or relevance-label fields in the case payloads. The separate `smoke-v1-answer-key-smoke-v1-rerank-20261114T230000Z.jsonl` is local-only and must not be uploaded. Retrieval has been rerun, but answer generation and answer/citation review for this new context set are still pending.
- The answer prompt now explicitly says not to default to citation `[1]` and requests one bullet per supported item for explicitly numbered list questions, so the existing completeness check can flag omissions more reliably. These prompt changes do not establish that an online provider will follow the instructions; answer quality still requires review.
- A fresh retrieval-only run and online-input bundle are generated separately from the original baseline. The bundle contains the reranked contexts and current prompt, but does not run local Ollama answer generation.

### Manual review

Manual review uses a fixed judgment schema:

```json
{
  "answer_correct": true,
  "answer_grounded": true,
  "citation_supported": true,
  "completeness": true,
  "insufficient_evidence": null,
  "review_notes": ""
}
```

Use the complete fixed 50-question smoke sample as the initial calibration set, including all five regression cases. Keep the sample IDs fixed so human and automated judgments can be compared on the same cases.

Record agreement and disagreement by judgment dimension (correctness, groundedness, citation support, completeness, and abstention), including the number of comparable cases and the agreement statistic used. Treat the results as calibration evidence for this sample, not proof of broad judge validity. Add reviewed cases when disagreements are concentrated or the sample is insufficient to calibrate a dimension.

Manual judgments remain the calibration reference. Automated scores must not replace human review without a demonstrated correlation on a reviewed subset.

### Named evaluation framework comparison

Run one named evaluation framework (RAGAS or DeepEval; select one based on compatibility with the current answer and context records) on the same fixed smoke cases used for in-house metrics and human review. Record its package/version, metric configuration, input mapping, failures, and per-case outputs. Compare its judgments with the in-house checks and human labels, and document unsupported or non-comparable metrics. Do not add both frameworks solely for coverage, treat a framework aggregate score as ground truth, or make it a CI gate before its behavior is validated.

## Bottleneck analysis

Classify every system-failure case into one primary bottleneck:

- Retrieval candidate coverage
- Retrieval ranking
- Document selection
- Context expansion
- Context budget or truncation
- Generation comprehension
- Completeness
- Citation support
- Citation recall
- Insufficient-evidence handling

A question can have multiple secondary causes, but it must have one primary cause.

Track judge/reviewer disagreement, malformed judge output, and insufficient evaluation labels as evaluator uncertainty, separately from system-failure bottlenecks. Do not assign evaluator uncertainty as a retrieval or generation defect. If several system failures apply, assign the earliest evidenced failure in the pipeline as primary (candidate coverage, ranking/document selection, context construction, generation/completeness, then citation/abstention handling); retain other causes as secondary.

Use this matrix for the decision:

| Failure group | Observed cause | Next action |
| --- | --- | --- |
| Relevant evidence absent from candidates | Index recall/candidate coverage | Improve indexing or retrieval candidates |
| Evidence present but not top 10 | Ranking | Consider reranking or fusion tuning |
| Relevant evidence in a lower-ranked document | Document-selection logic | Add evidence-based document selection |
| Evidence selected but answer unsupported | Generation prompt or model | Improve generation and verifier |
| Complete answer exists but citations are incomplete | Citation instruction/mapping | Improve citation prompting and validation |
| Multi-part answer omits items | Completeness guard/prompting | Improve completeness handling |
| Correct evidence and answer | No production change | Record as passing regression |

Do not optimize retrieval tuning while retrieval already achieves expected coverage on answerable cases. Do not change prompts or fallbacks while a retrieval failure is primary.

## Implementation sequence

### 1. Evaluation data structures

Add typed records for:

- Retrieval evaluation case
- Retrieval run result
- Answer run result
- Claim-level citation judgment
- Manual review
- Run summary

Keep schema changes centralized and versioned.

### 2. Batch retrieval runner

Add a deterministic runner that:

- Loads fixed case IDs or a seeded sample
- Executes the selected retrieval configuration
- Records document/chunk ranks, scores, candidates, and latency
- Computes document-level retrieval metrics
- Writes machine-readable JSONL and summary files

The initial fixed-sample implementation is `src/evaluation/run_smoke_evaluation.py`. Run it from the project root with:

```powershell
py -3.12 -m evaluation.run_smoke_evaluation
```

It uses the frozen `smoke-v1` IDs, the existing hybrid RRF configuration, and the provisional relevance labels. It writes one retrieval record and one answer record per case plus a run summary under `data/eval/runs/`. The summary reports retrieval metrics and coverage, but explicitly leaves answer-quality judgments pending human review. The separate insufficient-evidence fixture is also run and reported apart from the 50 test cases.

The first completed run (`smoke-v1-20261110T041515Z`) retrieved the relevant document in the top 50 for 47/50 cases; the provisional-label aggregates were Recall@5 0.92, Recall@10 0.94, MRR 0.845, and nDCG@10 0.8682. One answer-generation case (`test-926`) failed because the Ollama claim verifier returned malformed JSON; it is recorded as a generation error, not counted as an answer-quality pass or retrieval failure. One case had an invalid citation ID and one triggered a completeness warning. The insufficient-evidence response expressed abstention, but emitted an unnecessary citation and remains pending human review. These measurements are calibration results on draft labels, not final quality claims.

### 3. End-to-end answer runner

Add a runner that:

- Uses the same fixed retrieval run as its input
- Uses the answer-generation configuration
- Records selected contexts and prompt/model metadata
- Maps output citations back to source passages
- Runs automated claim, completeness, and citation checks

The answer runner must support a fixture/mocked provider mode for deterministic tests and Ollama live mode for representative runs.

### 4. Judge and manual-review tooling

Add structured Ollama judging for a reviewed sample and scripts that:

- Merge automated results with human review
- Show disagreement rows
- Preserve review timestamps and reviewer notes
- Prevent overwriting existing manual judgments

### 5. Failure analysis report

Generate aggregate tables and per-case failure lists:

- Retrieval metrics and candidate coverage
- Answer-quality metrics
- Citation precision and recall
- Completeness and insufficient-evidence rates
- Primary bottleneck counts
- Worst-performing question categories
- Lower-ranked-relevant-document cases

Keep raw per-case records for reproducibility.

### 6. Baseline and follow-up comparisons

Use separate run IDs for each configuration. Compare:

- Retrieval baseline: dense, BM25, hybrid RRF
- Answer configuration: default context, selected-document expansion, and final prompt version
- Optional candidate reranking after it is justified by failure analysis; retain the baseline configuration until smoke and broader-sample results are reviewed

The reranker can be evaluated on the fixed smoke set without running slow local answer generation:

```powershell
py -3.12 -m evaluation.run_smoke_evaluation --retrieval-only --reranker-model cross-encoder/ms-marco-MiniLM-L-6-v2 --candidate-count 200 --run-id <new-run-id>
py -3.12 -m evaluation.export_online_smoke_inputs --source-run-id <new-run-id>
```

Report absolute deltas and number of questions changed, not only aggregate percentages.

### 7. Deterministic CI evaluation gate

Add a fast pytest gate using fixed fixtures and a mocked provider. It must not require Ollama, network access, credentials, or live model judgments. Gate deterministic invariants with explicit fixture expectations: metric calculations and ranking order, source/citation mapping, reference-answer isolation from generation and support-judge inputs, and required output fields. A deliberately broken citation mapping or invariant must fail with the affected case IDs. Do not derive CI pass/fail thresholds by recalculating the current live baseline; keep model-dependent quality scores and baseline comparisons as reported evaluation results, not required pull-request checks. Live model-based evaluation remains manual or scheduled. The provider-free gate is run by `.github/workflows/deterministic-evaluation.yml`.

## Temporary fallbacks policy

Case-specific answer metadata fallbacks may remain only in the active five-case regression scope. They must:

- Be isolated from the generic answer path
- Generate a clear warning in logs and output metadata
- Have regression tests
- Be removed when generic source-grounded extraction passes equivalent cases

No broader evaluation metric may use dataset reference-answer fields as generation evidence. Evaluation references are allowed only for judging correctness, never as hidden context passed to the model.

## Tests

### Unit tests

- Fixed sample selection and seed handling
- Metric calculations for Recall@K, MRR, precision, and nDCG
- Citation precision and recall on known claims
- Completeness detection for numeric and multi-part requests
- Document-level relevance metric behavior, including duplicate chunks, no-relevant-document cases, and missing results
- Invalid JSON judge handling
- Separation of reference-answer inputs from generation and evidence-support judging
- No overwrite behavior in review merge scripts
- Primary-failure classification precedence
- Deterministic gate behavior, including an injected citation-mapping or output-invariant failure

### Integration tests

- One fixture retrieval run produces a valid summary.
- The end-to-end runner preserves source IDs and citation mappings.
- Automated judge output is normalized without losing uncertainty.
- Manual judgments merge without overwriting reference fields.
- Five-case regression results remain stable.
- Reference answers are absent from generation context and evidence-support judge inputs.
- Fixture-based CI evaluation runs without external services and fails on an injected citation-mapping or output-invariant regression.

### Live validation

- Run the 50-question smoke sample with Ollama.
- Manually review all 50 fixed smoke cases, including all five regression cases.
- Run one named evaluation framework on the same fixed smoke cases and compare its judgments with in-house checks and human labels.
- Run the representative 500-question sample once the smoke sample is stable.
- Run retrieval-only metrics on every answer-evaluation dataset.
- Repeat the five-case live benchmark after each generation or retrieval change.

## Success criteria

Retrieval and answer evaluation is complete when:

- The 50-question smoke sample and representative 500-question sample have reproducible run IDs.
- Retrieval Recall@5, Recall@10, MRR, and nDCG@10 are reported for each answer sample.
- Candidate coverage and generation-context coverage are reported.
- Answer correctness, groundedness, faithfulness, citation precision, citation recall, completeness, and insufficient-evidence behavior are reported.
- All 50 smoke cases have human calibration judgments, including the five regression cases.
- One named evaluation framework has been run on the fixed smoke cases, with versioned configuration and documented comparison against in-house checks and human judgments.
- Automated judge and human judgment disagreements are documented.
- Every failure has a primary bottleneck classification.
- The five manual cases remain passing regression checks.
- A deterministic provider-free CI gate passes on fixed expected fixtures and fails on an injected citation-mapping or output-invariant regression; live model quality scores are reported separately and do not determine pull-request pass/fail.
- Results identify whether retrieval tuning and reranking are justified.
- Retrieval aggregates disclose relevance-label coverage and excluded/unjudged cases; answer aggregates disclose claim-level scoring and uncertain judgments.

## Exit decision

If the primary failures come from missing retrieval coverage or ranking, proceed to optional retrieval tuning and reranking.

If most failures come from generation, prompts, context construction, or citation handling, improve answer generation and rerun evaluation first.

If retrieval and generation metrics are already adequate but human differences remain concentrated in ambiguous or malformed reference answers, document dataset limitations rather than tuning toward those cases.
