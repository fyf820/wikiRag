# wikiRag — 评估驱动的模块化 RAG 系统

[![deterministic-evaluation](https://github.com/fyf820/wikiRag/actions/workflows/deterministic-evaluation.yml/badge.svg)](https://github.com/fyf820/wikiRag/actions/workflows/deterministic-evaluation.yml)
[![eval-gate](https://github.com/fyf820/wikiRag/actions/workflows/eval-gate.yml/badge.svg)](https://github.com/fyf820/wikiRag/actions/workflows/eval-gate.yml)
![python](https://img.shields.io/badge/python-3.12-blue)
![tests](https://img.shields.io/badge/tests-pytest-informational)

一个面向 Wikipedia 语料的模块化检索增强生成（RAG）流水线，用于产出有依据的
问答结果。它要解决的核心问题是：**检索与生成的变化应当被度量，而不是凭感觉**。
混合检索、可选的 cross-encoder 重排、评估工具链（RAGAS / DeepEval）、带故障注入的
CI 回归门禁、以及可选的 OpenTelemetry 追踪，都包含在同一条流水线里。

**配套项目：** [wikiAgent](https://github.com/fyf820/wikiAgent) —— 基于 LangGraph
的研究型 Agent，它消费本项目的 MCP Server（`search_docs`、`get_doc`、
`list_collections`），用可核验的引用回答多步研究问题。

---

## 为什么做这个项目

大多数 RAG Demo 失败在两个相同的地方：说不出自己的数据上混合检索为什么比纯向量
好，以及 Prompt 悄悄改坏了 grounding 却没有人发现。这个项目把这两件事当成一等公民：

- **检索靠指标选，不靠习惯。** 混合检索（Dense + BM25 + RRF）是在冻结的 2,399 题
  测试集上跑赢了纯向量与纯 BM25 基线之后，才被设为默认路径（数据见下文）。
- **评估是流水线的一部分**，不是另一个 notebook：golden set、指标运行器、CI
  阈值，以及一个会把 grounding 指令删掉时失败（红）、恢复后通过（绿）的提示词
  故障注入测试。
- **诚实在头条数字之上。** 数据集自带的相关性标签按原样使用，且**未经独立裁定**；
  下文凡是基于此的结果都标注了 provisional（暂定）。

## 核心特性

- **模块化流水线** —— 摄取、分块、向量化、检索（向量 / BM25 / 混合 / 重排）、
  带引用的生成、评估、追踪、MCP Server、Agent 接口。
- **可度量的混合检索** —— 向量嵌入 + BM25，用 Reciprocal Rank Fusion（k=60）融合；
  cross-encoder 重排可用，但**保持可选（opt-in）**（原因见结果与局限）。
- **三层评估** —— 2,399 题检索基线、500 题冻结样本的配对 A/B、50 题 RAGAS /
  DeepEval 答案质量试点，附分阶段评审工具。
- **CI 质量门禁** —— `evals/test_rag_quality.py` 的基线相对回归阈值 +
  `evals/test_fault_injection.py` 的提示词 grounding 故障注入（红/绿演示截图在
  `docs/images/`）。
- **尊重隐私的可观测性** —— 可选的 OpenTelemetry span，覆盖稠密检索、BM25、RRF、
  重排、上下文准备与生成。默认关闭；span 只记录运行元数据与来源 ID，不含问题、
  提示词、答案或文档原文。支持导出到 Langfuse Cloud。

## 架构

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
                                        │  由 wikiAgent 应用层消费
```

## 项目结构

- `src/api/` —— 为未来 HTTP API 预留的包（当前为空占位）
- `src/ingestion/` —— 文档发现、加载与增量更新
- `src/chunking/` —— 文档解析与分块策略
- `src/embeddings/` —— 向量模型提供方与批量索引
- `src/retrieval/` —— 向量、关键词、混合检索与重排组件
- `src/generation/` —— 提示词、答案生成与引用
- `src/evaluation/` —— golden 数据集与检索/答案指标
- `src/tracing/` —— 追踪、指标与可观测性
- `src/config/` —— 环境与应用配置
- `src/agent/` —— 编排与后续工具流
- `tests/unit/` —— 组件测试
- `tests/integration/` —— 端到端服务测试
- `tests/evaluation/` —— RAG 质量回归测试
- `evals/` —— 冻结的 golden set、答案产物、指标运行器、CI 门禁测试
- `data/documents/` —— 本地样本文档与摄取夹具
- `data/eval/` —— 评估数据集与期望结果
- `docs/planning/` —— 规划文档与阶段总结
- `docs/decisions/` —— 架构决策记录（ADR）

---

## 结果

以下数字全部可在 `evals/` 与 `docs/planning/` 中复现，并各自带有保留意见 —— 引用前请先读。

### 检索基线 —— 2,399 题

混合检索（dense + BM25 + RRF，k=60）对比单路径基线：

| 指标（2,399 题） | 混合检索（dense + BM25 + RRF） | 纯向量 | 纯 BM25 |
| --- | ---: | ---: | ---: |
| Recall@5 | 96.00% | — | — |
| Recall@10 | 97.25% | 93.58% | 96.17% |
| MRR | 0.935 | — | — |
| nDCG@10 | 0.944 | — | — |

基于这组数据，混合检索成为默认检索路径。

### 配对检索对照 —— 500 题冻结样本

| 指标（500 题冻结样本） | 基线：RRF200 | 当前：RRF200 + cross-encoder | 变化 |
| --- | ---: | ---: | ---: |
| Recall@5 | 97.0% | 97.6% | +0.6 pp |
| Recall@10 | 97.4% | 98.0% | +0.6 pp |
| MRR | 0.9484 | 0.9677 | +0.0193 |
| nDCG@10 | 0.9544 | 0.9702 | +0.0158 |
| Top-10 覆盖 | 486/500 | 490/500 | +4 例 |

这些检索数字是**暂定的**：来源相关性标签未经逐条独立核验。重排保持可选，且本对照
**不能证明答案质量提升**。

### 答案质量试点 —— 50 题固定样本（RAGAS / DeepEval 裁判）

| 指标（50 题固定样本） | 基线答案 | 上下文复核修订版 | 变化 |
| --- | ---: | ---: | ---: |
| Faithfulness（RAGAS） | 0.598 | 0.604 | +0.006 |
| Answer relevancy（RAGAS） | 0.685 | 0.728 | +0.043 |
| Answer completeness（DeepEval GEval） | 0.162 | 0.202 | +0.040 |

仅为探索性估计：本地 `qwen2.5:3b` 裁判、三个指标；修订版答案是在看过参考答案之后
编辑的，因此属于开发期对照，不是盲评。该轮未评分 context precision / recall 与
citation support。

完整历史、决策与保留意见见
[Phase 5 总结](docs/planning/PHASE5_SUMMARY.md)。

---

## 快速开始

环境要求：64 位 **Python 3.12**（数据集包依赖 PyArrow）；本地生成需要 **Ollama**
提供 `qwen2.5:7b`。

```powershell
py -3.12 -m pip install -e .
py -3.12 -m ingestion.download_hf_dataset

$env:PYTHONPATH = "src"
py -3.12 -m generation.local_rag "What is BM25 used for?"
```

项目使用 [neural-bridge/rag-dataset-12000](https://huggingface.co/datasets/neural-bridge/rag-dataset-12000)。
下载脚本会在 `data/` 下准备原始行、标准化文档记录以及检索/答案评估用例。
Hugging Face 缓存与生成的大 JSONL 属于本地数据，不提交到仓库。

需要时可用 `--ollama-model`、`--index` 覆盖模型或索引。

## 测试

```powershell
$env:PYTHONPATH = "src"
py -3.12 -m pytest -q                        # 单元 + 集成 + 评估测试
py -3.12 -m pytest evals/test_fault_injection.py -q   # 提示词 grounding 故障注入
```

测试覆盖组件行为、端到端服务路径与 RAG 质量回归，共收集到 **126 个测试**
（`py -3.12 -m pytest --collect-only -q`）；CI 会在每次 PR 与 push 到 `main` 时运行。

`deterministic-evaluation` workflow 在每次 PR 与 push 到 `main` 时运行；
`eval-gate.yml` 也会在 PR 与 push 到 `main` 时触发，并支持手动 `workflow_dispatch`。
`eval-gate.yml` 会用 PR 的生成代码基于冻结 golden 上下文重新生成 50 题答案，
再按相对基线的阈值评分；检索上下文仍是冻结的，因此检索改动尚未被该门禁覆盖。
两者状态都以徽章形式显示在本 README 顶部。
### 评估 CI 门禁（P1）

| 组件 | 文件 | 触发 |
|-----------|------|---------|
| 质量阈值（回归守护） | `evals/test_rag_quality.py` | PR / push 到 `main` |
| 提示词 grounding 守护（故障注入） | `evals/test_fault_injection.py` | PR / push 到 `main` |

基线分数（50 例 golden set）是对原始答案用 Ollama `qwen2.5:3b` 测得的暂定值。它们
**不是**行业标准阈值，而是相对基线的回归守护：只有当某个指标比基线低出超过容差时
PR 才失败，而不是撞到某个任意设定的分数线。

| 指标 | 基线 | 容差 | CI 阈值 |
|--------|----------|-----------|--------------|
| Faithfulness（RAGAS） | 0.598 | −0.05 | ≥ 0.548 |
| Answer Relevancy（RAGAS） | 0.685 | −0.07 | ≥ 0.615 |
| Answer Completeness（DeepEval GEval） | 0.162 | −0.15 | ≥ 0.012 |
| Context Precision | 0.425 | −0.10 | ≥ 0.325 |
| Context Recall | 1.000 | −0.15 | ≥ 0.850 |
| Citation Support | 0.200 | −0.10 | ≥ 0.100 |

故障注入演示（红/绿循环）：

1. **绿（正常）**：`pytest evals/test_fault_injection.py -v` —— 全部通过。
2. **红（改坏）**：把 `src/generation/answer_generator.py` 中 `build_prompt()` 的
   `using only the numbered passages` 删掉后重跑 ——
   `test_prompt_contains_grounding_phrase` 失败。
3. **恢复**：把 grounding 指令加回去 —— 全部通过。

![CI green — 故障注入测试全部通过](docs/images/ci-eval-green.png)
![CI red — grounding 短语缺失，测试失败](docs/images/ci-eval-red.png)
![Prompt diff — 正常与改坏提示词对比](docs/images/prompt-diff.png)

### RAG 质量评估细节

当前生效的冻结评估语料是
[`evals/golden_set.jsonl`](evals/golden_set.jsonl)：恰好 50 例，含 RAGAS 兼容的
`question`、`ground_truth`、`contexts` 列，以及 `case_id` 与来源字段。它是固定种子
的抽样，在 `smoke-v1` 与 `representative-500-v1` 之间均衡（各 25 例）。此前的 100 例
文件保留为 [`evals/golden_set-100-v1-archive.jsonl`](evals/golden_set-100-v1-archive.jsonl)
用于历史复现。

来源相关性标签与参考答案由数据集提供、未经独立裁定，因此它仍是**暂定评估集**，
不是完全经过人工验证的 gold 数据。当前生效的
[`evals/candidate_answers.jsonl`](evals/candidate_answers.jsonl) 包含对应的 50 条
基线答案。

用 Ollama 在本地跑裁判评估（不需要云端 API key）：

```powershell
$env:OLLAMA_JUDGE_MODEL      = "qwen2.5:3b"
$env:OLLAMA_EMBEDDING_MODEL  = "nomic-embed-text"
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
python -m pip install -e ".[eval,dev]"
python -m evals.run_quality_eval --min-cases 50 --max-workers 1
python -m pytest evals/test_rag_quality.py -q
```

RAGAS 评估 faithfulness、answer relevancy、context precision、context recall；
DeepEval GEval 评估 citation support 与 answer completeness。

50 例复核中观察到的失败模式（作为系统边界记录，不作宣传）：

- **答案畸形或被截断**：`test-420` 返回了破碎片段而非要求的字符列表；`test-707`
  在句中结束；`test-1679` 没给出产品用途就停了。
- **遗漏细节**：`test-988` 漏了参与前检查；`test-926` 漏了部分受支持的配方变体；
  `test-192` 漏了活动日期。
- **错误或无依据的说法**：`test-2257` 说错了数据库关注点；`test-2159` 用泛泛的
  增长描述代替了具体进展；`test-1873` 给出了无关的硬盘细节。`test-487` 起初被标记，
  但后续检查确认检索到的段落支持其 handling/toxin 说法。
- **证据缺口**：部分上下文不含可支撑答案的内容，例如 `test-60`；在检索补齐证据前，
  弃答是恰当行为。
- **裁判不确定性**：当前裁判是小体量本地模型，来源标签与参考答案均为暂定，且修订版
  看过参考答案。分数变化不能作为答案质量普遍提升的独立证据。

---

## 可观测性与追踪

本地答案路径的可选 OpenTelemetry span 覆盖稠密检索、BM25、RRF、可选 cross-encoder
重排、上下文准备与生成。追踪默认关闭。span 只包含运行元数据与来源 ID，不含问题、
提示词、答案或文档原文。LLM 生成 span 记录 token、成本与耗时。

```powershell
python -m pip install -e ".[tracing]"
$env:RAG_TRACING_ENABLED = "true"
$env:OTEL_EXPORTER_OTLP_TRACES_ENDPOINT = "https://your-collector.example/api/public/otel/v1/traces"
$env:OTEL_EXPORTER_OTLP_HEADERS = "Authorization=Basic <base64(public_key:secret_key)>,x-langfuse-ingestion-version=4"
```

Langfuse Cloud 通过 `.env` 中的 `LANGFUSE_PUBLIC_KEY` 与 `LANGFUSE_SECRET_KEY`
支持（端点与 Basic auth 自动配置）。**不要提交凭据。**

带评估追踪链接运行：

```powershell
py -3.12 -m generation.local_rag "What is BM25 used for?" --run-id <run-uuid> --case-id <case-id>
```

## 局限与下一步

坦白列出，因为这些才是评审者首先该检查的部分：

- **标签为暂定。** 数据集自带的相关性标签与参考答案未经独立裁定，检索与答案分数
  继承了这一不确定性。
- **重排保持可选。** 它改善了配对检索指标，但会增加延迟 —— 有一次记录到的重排
  案例耗时 2,595.95 秒，这一离群值需要单独的运维处理。仅凭检索分数不建议将其
  提升为默认。
- **质量阈值是相对基线的。** `evals/test_rag_quality.py` 只会在某个指标相对
  `evals/baseline_scores.json` 的下降超过容差时失败，不存在统一的 0.70 分数线。
  基线和容差仍是暂定值，在被当作生产质量门槛前需要重新验证。
- **评估门禁会从 PR 代码重新生成答案。** `eval-gate.yml` 运行
  `evals/regenerate_gate_answers.py`，用 PR 的 `OllamaGenerator` 和冻结 golden
  上下文重建 `candidate_answers.jsonl`，然后用六项指标按相对基线阈值评分。
  golden set、基线和门禁脚本已入库；生成的答案和报告是 workflow 产物。这是答案生成
  回归检查，不是检索回归检查，分数仍是 provisional 的 LLM judge 估计。
  多租户 API。
- **追踪待办。** 评估 `run_id`/`case_id` 与安全的运行元数据已经写入 span；尚未完成的
  是请求边界 ID、通用脱敏 helper、MCP tool span、可复核的端到端导出证据、脱敏 trace
  演练和受控故障/重试测试（见 [可观测性计划](docs/planning/OBSERVABILITY_AND_MCP_IMPLEMENTATION_PLAN.md)）。

## 相关

- [wikiAgent](https://github.com/fyf820/wikiAgent) —— LangGraph 研究型 Agent
  （TAO 循环、护栏、引用核验），消费本项目的 MCP Server。

## 许可

MIT —— 见 [LICENSE](LICENSE)。
