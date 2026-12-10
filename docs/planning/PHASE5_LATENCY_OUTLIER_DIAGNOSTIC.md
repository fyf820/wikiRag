# Phase 5 latency outlier diagnostic

## Result

The historical `test-1329` latency outlier did not reproduce. Three reranker replays took 7.23, 6.61, and 7.12 seconds total. The measured cross-encoder component took 7.15, 6.55, and 7.04 seconds, respectively. A matched RRF200 replay took 0.23 seconds. The historical 2,595.95-second observation is about 365 times the rerun median and remains unexplained.

The historical second-slowest case, `test-319` (46.87 seconds), took 7.13 seconds on one rerun, including 7.05 seconds in the cross-encoder.

## Method and evidence

- Replayed only `test-1329` with the saved `test-baseline` index, candidate count 200, top 10, and answer generation disabled.
- Ran one RRF200 control and three independent reranked processes. Replayed `test-319` once with reranking as a comparison.
- Used 64-bit Python 3.12.2, CPU PyTorch 2.15.0, Sentence Transformers 6.2.0, and cached model files in Hugging Face offline mode. No model downloads were needed.
- New records include separate dense, BM25, fusion, reranker, context-expansion, and total retrieval timings. The historical 500-case record has only total timing, so the original 2,595.95-second event cannot be attributed to a component.

| Replay | Dense | BM25 | Fusion | Cross-encoder | Expansion | Total |
|---|---:|---:|---:|---:|---:|---:|
| `test-1329` RRF200 | 0.144 s | 0.083 s | <0.001 s | ? | 0.001 s | 0.229 s |
| `test-1329` rerank 1 | 0.024 s | 0.057 s | <0.001 s | 7.151 s | 0.002 s | 7.235 s |
| `test-1329` rerank 2 | 0.018 s | 0.038 s | <0.001 s | 6.554 s | 0.001 s | 6.611 s |
| `test-1329` rerank 3 | 0.024 s | 0.048 s | <0.001 s | 7.041 s | 0.001 s | 7.115 s |
| `test-319` rerank 1 | 0.019 s | 0.060 s | <0.001 s | 7.046 s | 0.001 s | 7.127 s |

The reranker scored 385 fused candidates for `test-1329` and 380 for `test-319`. The relevant document ranked first in each reranked replay. These timings exclude cross-encoder model construction, which occurs before per-case timers start.

## Interpretation and next action

The reranker adds about 6.9 seconds for these cases on this CPU, versus 0.23 seconds for RRF200. That is a meaningful normal latency cost, but it does not explain the historical 43-minute spike. Because the spike did not recur across three reranker replays and the second-slowest case also returned to normal, treat the extreme value as a transient/unresolved event rather than representative latency. No root cause can be established from the historical record.

Keep reranking opt-in. Use the new component timings in future retrieval runs and investigate any new extreme case with its process/host conditions recorded. A full 500-case retrieval replay is not necessary to explain this single outlier unless similar spikes recur.

## Run artifacts

One-case sample/label inputs are `data/eval/samples/phase5-latency-investigation-test-1329-v1.json` and its `-relevance.json` file; the comparison case is `phase5-latency-investigation-test-319-v1.json` with its matching relevance file. Raw outputs are in `data/eval/runs/` under run IDs `phase5-latency-1329-rrf200-offline-20261117`, `phase5-latency-1329-rerank200-replay1-20261117` through `replay3`, and `phase5-latency-319-rerank200-replay1-20261117`.
