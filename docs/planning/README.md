# Planning

- [PROJECT_PLAN.md](./PROJECT_PLAN.md) — overall implementation phases and current status
- [CHUNKING_PLAN.md](./CHUNKING_PLAN.md) — baseline chunking and evaluation guideline
- [RETRIEVAL_PLAN.md](./RETRIEVAL_PLAN.md) — basic retrieval baseline and improvement guideline
- [ANSWER_GENERATION_PLAN.md](./ANSWER_GENERATION_PLAN.md) — Ollama-first answer generation, citations, provider abstraction, and evaluation
- [RETRIEVAL_AND_ANSWER_EVALUATION_PLAN.md](./RETRIEVAL_AND_ANSWER_EVALUATION_PLAN.md) — sampled retrieval and answer-quality evaluation, metrics, and bottleneck analysis
- [OBSERVABILITY_AND_MCP_IMPLEMENTATION_PLAN.md](./OBSERVABILITY_AND_MCP_IMPLEMENTATION_PLAN.md) — observability/tracing and a read-only knowledge-base MCP server

Place the main project plan here as `PROJECT_PLAN.md`.

Use one document per phase or experiment when plans become detailed, for example:

- `PROJECT_PLAN.md` — overall scope, milestones, risks, and acceptance criteria
- `MVP.md` — minimum implementation for the first working release
- `FEATURE_IDEAS.md` — ideas that are not yet committed
- `RAG_EVALUATION.md` — evaluation design and quality targets

Keep completed milestones and original decisions short and easy to find. Use architectural decision records in `docs/decisions/` for choices that affect the project's long-term structure.
