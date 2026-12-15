"""Run RAGAS and DeepEval with Ollama, OpenCode, or Gemini models."""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import math
import random
import os
import threading
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    # Keep the local Ollama path usable without the optional eval dependencies.
    pass

# This local evaluation does not need external usage telemetry.
os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")

AVAILABLE_METRICS = (
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
    "citation_support",
    "answer_completeness",
)


class RequestPacer:
    """Space model requests out to stay below a provider's per-minute limit."""

    def __init__(self, interval_seconds: float) -> None:
        self.interval_seconds = max(0.1, interval_seconds)
        self._next_request = 0.0
        self._lock = threading.Lock()

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            wait_seconds = max(0.0, self._next_request - now)
            self._next_request = max(now, self._next_request) + self.interval_seconds
        if wait_seconds:
            time.sleep(wait_seconds)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"No records in {path}")
    return rows


def opencode_server_auth_header() -> dict[str, str] | None:
    password = os.getenv("OPENCODE_PASSWORD", "").strip()
    if not password:
        return None
    token = base64.b64encode(f"opencode:{password}".encode()).decode()
    return {"Authorization": f"Basic {token}"}


def opencode_server_generate(
    prompt: str,
    server_url: str,
    model_ref: dict[str, str] | None = None,
    timeout: int = 240,
) -> str:
    body: dict[str, Any] = {"prompt": prompt}
    if model_ref is not None:
        body["model"] = model_ref
    headers = {"Content-Type": "application/json"}
    auth = opencode_server_auth_header()
    if auth is not None:
        headers.update(auth)
    request = urllib.request.Request(
        f"{server_url.rstrip('/')}/api/experimental/generate/text",
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:1000]
        raise RuntimeError(f"OpenCode server returned HTTP {exc.code}: {detail}") from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise RuntimeError(
            f"Cannot reach OpenCode server at {server_url}. Start it with `opencode serve --hostname 127.0.0.1 --port 4096`."
        ) from exc
    try:
        text = payload["data"]["text"]
    except (KeyError, TypeError) as exc:
        raise RuntimeError("OpenCode server response did not include data.text") from exc
    if not isinstance(text, str) or not text.strip():
        raise RuntimeError("OpenCode server returned an empty response")
    return text


def _measure_with_retry(metric, case, retries: int = 3):
    """Run a DeepEval metric.measure with retries; return (score, reason) or (None, err)."""
    last_exc = None
    for attempt in range(retries):
        try:
            metric.measure(case)
            return float(metric.score or 0.0), metric.reason
        except Exception as exc:  # noqa: BLE001 - degrade gracefully
            last_exc = exc
            print(f"DeepEval measure failed (attempt {attempt + 1}/{retries}): {exc!r}", flush=True)
    return None, str(last_exc)


def evaluate(
    golden_path: Path,
    answers_path: Path,
    output_path: Path,
    limit: int | None = None,
    minimum_cases: int = 50,
    seed: int = 20261120,
    max_workers: int = 1,
    provider: str = "ollama",
    metrics: list[str] | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    run_id = str(uuid.uuid4())
    run_started_at = datetime.now(timezone.utc).isoformat()
    selected_metrics = list(metrics or AVAILABLE_METRICS)
    invalid_metrics = sorted(set(selected_metrics) - set(AVAILABLE_METRICS))
    if invalid_metrics:
        raise ValueError(f"Unknown metrics: {', '.join(invalid_metrics)}")
    if len(set(selected_metrics)) != len(selected_metrics):
        raise ValueError("Metric names must be unique")
    if not selected_metrics:
        raise ValueError("Select at least one metric")
    gemini_pacer: RequestPacer | None = None
    if provider == "ollama":
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
        judge_name = os.getenv("OLLAMA_JUDGE_MODEL", "qwen2.5:7b")
        embedding_name = os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text")
        try:
            with urllib.request.urlopen(f"{base_url}/api/tags", timeout=5) as response:
                if response.status != 200:
                    raise RuntimeError(f"Ollama returned HTTP {response.status}")
        except (urllib.error.URLError, TimeoutError) as exc:
            raise RuntimeError(f"Cannot reach Ollama at {base_url}. Start Ollama and pull {judge_name} and {embedding_name}.") from exc
    elif provider in {"opencode", "gemini"}:
        if provider == "gemini":
            prefix = "GEMINI"
            default_base_url = "https://generativelanguage.googleapis.com/v1beta/openai/"
            default_judge_model = "gemini-3.5-flash-lite"
            default_embedding_model = "gemini-embedding-001"
            api_key = os.getenv("GEMINI_API_KEY", "").strip()
            gemini_pacer = RequestPacer(
                float(os.getenv("GEMINI_REQUEST_INTERVAL_SECONDS", "5"))
            )
            if not api_key:
                raise RuntimeError("Set GEMINI_API_KEY in .env or the environment before using --provider gemini.")
        else:
            prefix = "OPENCODE"
            default_base_url = "https://opencode.ai/inference/openai/v1"
            default_judge_model = ""
            default_embedding_model = "text-embedding-3-small"
            api_key = os.getenv("OPENCODE_API_KEY", "").strip()
        base_url = os.getenv(f"{prefix}_BASE_URL", default_base_url).rstrip("/")
        judge_name = os.getenv(f"{prefix}_JUDGE_MODEL", default_judge_model).strip()
        embedding_name = os.getenv(
            f"{prefix}_EMBEDDING_MODEL", default_embedding_model
        ).strip()
        embedding_api_key = os.getenv(f"{prefix}_EMBEDDING_API_KEY", api_key).strip()
        embedding_base_url = os.getenv(
            f"{prefix}_EMBEDDING_BASE_URL", default_base_url
        ).rstrip("/")
        if not api_key:
            raise RuntimeError(f"Set {prefix}_API_KEY before using --provider {provider}.")
        if not judge_name:
            raise RuntimeError(f"Set {prefix}_JUDGE_MODEL to a chat model ID enabled for this API key.")
        if not embedding_api_key:
            raise RuntimeError(f"Set {prefix}_EMBEDDING_API_KEY or {prefix}_API_KEY for the hosted embedding model.")
    elif provider == "opencode-server":
        base_url = os.getenv("OPENCODE_SERVER_URL", "http://127.0.0.1:4096").rstrip("/")
        model_name = os.getenv("OPENCODE_MODEL", "").strip()
        judge_name = model_name or "OpenCode configured default"
        if model_name:
            if "/" not in model_name:
                raise RuntimeError("OPENCODE_MODEL must use provider/model format, or be unset to use the server's default model.")
            provider_id, model_id = model_name.split("/", 1)
            model_ref = {"providerID": provider_id, "id": model_id}
        else:
            model_ref = None
        embedding_base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
        embedding_name = os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text")
        info_headers = {}
        auth = opencode_server_auth_header()
        if auth is not None:
            info_headers.update(auth)
        try:
            info_request = urllib.request.Request(
                f"{base_url}/api/info", headers=info_headers
            )
            with urllib.request.urlopen(info_request, timeout=5) as response:
                if response.status != 200:
                    raise RuntimeError(f"OpenCode server returned HTTP {response.status}")
        except (urllib.error.URLError, TimeoutError) as exc:
            raise RuntimeError(
                f"Cannot reach OpenCode server at {base_url}. Start it with `opencode serve --hostname 127.0.0.1 --port 4096`."
            ) from exc
        try:
            with urllib.request.urlopen(f"{embedding_base_url}/api/tags", timeout=5) as response:
                if response.status != 200:
                    raise RuntimeError(f"Ollama returned HTTP {response.status}")
        except (urllib.error.URLError, TimeoutError) as exc:
            raise RuntimeError(
                f"OpenCode server mode uses local embeddings; start Ollama and pull {embedding_name}."
            ) from exc
    else:
        raise ValueError("provider must be 'ollama', 'opencode', 'opencode-server', or 'gemini'")

    golden, answers = load_jsonl(golden_path), load_jsonl(answers_path)
    by_id = {str(row["case_id"]): row for row in golden}
    answer_map = {str(row["case_id"]): row for row in answers}
    if len(by_id) != len(golden) or len(answer_map) != len(answers):
        raise ValueError("Duplicate case_id in input")
    selected = [row for row in golden if str(row["case_id"]) in answer_map]
    previous_per_case: list[dict[str, Any]] = []
    if resume and output_path.exists():
        try:
            previous = json.loads(output_path.read_text(encoding="utf-8"))
            completed_ids = {str(cid) for cid in previous.get("case_ids", [])}
            previous_per_case = previous.get("per_case", [])
        except Exception:  # noqa: BLE001 - unreadable resume file; start fresh
            completed_ids = set()
            previous_per_case = []
        if completed_ids:
            selected = [row for row in selected if str(row["case_id"]) not in completed_ids]
    else:
        completed_ids = set()
    if limit is not None:
        if limit < 1:
            raise ValueError("--limit must be positive")
        grouped: dict[str, list[dict[str, Any]]] = {}
        for row in selected:
            grouped.setdefault(str(row.get("source_sample", "unknown")), []).append(row)
        rng = random.Random(seed)
        group_names = sorted(grouped)
        chosen: list[dict[str, Any]] = []
        # Allocate the requested pilot size evenly across source samples.
        for index, name in enumerate(group_names):
            quota = limit // len(group_names) + (1 if index < limit % len(group_names) else 0)
            chosen.extend(rng.sample(grouped[name], min(quota, len(grouped[name]))))
        if len(chosen) < limit:
            remaining = [row for row in selected if row not in chosen]
            chosen.extend(rng.sample(remaining, min(limit - len(chosen), len(remaining))))
        chosen_ids = {row["case_id"] for row in chosen}
        selected = [row for row in selected if row["case_id"] in chosen_ids]
    if len(selected) < minimum_cases:
        raise ValueError(f"Need at least {minimum_cases} matching answers; found {len(selected)}")

    records = []
    for item in selected:
        answer = answer_map[str(item["case_id"])]["answer"]
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError(f"Empty answer for {item['case_id']}")
        records.append({
            "user_input": item["question"],
            "response": answer,
            "retrieved_contexts": item["contexts"],
            "reference": item["ground_truth"],
        })

    from datasets import Dataset
    from ragas import evaluate as ragas_evaluate
    from ragas.run_config import RunConfig
    from ragas.metrics import answer_relevancy, context_precision, context_recall, faithfulness

    if provider == "ollama":
        from langchain_ollama import ChatOllama, OllamaEmbeddings

        ragas_llm = ChatOllama(model=judge_name, base_url=base_url, temperature=0, format="json")
        embeddings = OllamaEmbeddings(model=embedding_name, base_url=base_url)
    elif provider == "opencode-server":
        from langchain_core.language_models.chat_models import BaseChatModel
        from langchain_core.messages import AIMessage
        from langchain_core.outputs import ChatGeneration, ChatResult
        from langchain_ollama import OllamaEmbeddings

        class OpenCodeServerChatModel(BaseChatModel):
            server_url: str
            model_ref: dict[str, str] | None = None

            @property
            def _llm_type(self) -> str:
                return "opencode-server"

            @property
            def _identifying_params(self) -> dict[str, Any]:
                return {"model": judge_name, "server_url": self.server_url}

            def _generate(self, messages, stop=None, run_manager=None, **kwargs):
                parts = []
                for message in messages:
                    content = message.content
                    if not isinstance(content, str):
                        content = json.dumps(content, ensure_ascii=False)
                    parts.append(f"{message.type.upper()}:\n{content}")
                response_text = opencode_server_generate(
                    "\n\n".join(parts), self.server_url, self.model_ref
                )
                return ChatResult(generations=[ChatGeneration(message=AIMessage(content=response_text))])

        ragas_llm = OpenCodeServerChatModel(server_url=base_url, model_ref=model_ref)
        embeddings = OllamaEmbeddings(model=embedding_name, base_url=embedding_base_url)
    elif provider == "gemini":
        from google import genai
        from google.genai import types
        from langchain_core.embeddings import Embeddings
        from langchain_openai import ChatOpenAI
        from pydantic import PrivateAttr

        class RateLimitedGeminiChatModel(ChatOpenAI):
            _request_pacer = PrivateAttr()

            def __init__(self, *args, request_pacer: RequestPacer, **kwargs):
                super().__init__(*args, **kwargs)
                self._request_pacer = request_pacer

            def _generate(self, messages, stop=None, run_manager=None, **kwargs):
                self._request_pacer.wait()
                return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

            async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
                await asyncio.to_thread(self._request_pacer.wait)
                return await super()._agenerate(
                    messages, stop=stop, run_manager=run_manager, **kwargs
                )

        ragas_llm = RateLimitedGeminiChatModel(
            model=judge_name,
            api_key=api_key,
            base_url=base_url,
            temperature=0,
            max_retries=0,
            timeout=180,
            request_pacer=gemini_pacer,
        )
        embedding_client = genai.Client(api_key=api_key)

        class GeminiNativeEmbeddings(Embeddings):
            def embed_documents(self, texts: list[str]) -> list[list[float]]:
                if not texts:
                    return []
                response = embedding_client.models.embed_content(
                    model=embedding_name,
                    contents=texts,
                    config=types.EmbedContentConfig(task_type="SEMANTIC_SIMILARITY"),
                )
                if not response.embeddings:
                    raise RuntimeError("Gemini embedding API returned no vectors")
                return [list(item.values) for item in response.embeddings]

            def embed_query(self, text: str) -> list[float]:
                vectors = self.embed_documents([text])
                return vectors[0]

        embeddings = GeminiNativeEmbeddings()
    else:
        from langchain_openai import ChatOpenAI, OpenAIEmbeddings

        ragas_llm = ChatOpenAI(
            model=judge_name,
            api_key=api_key,
            base_url=base_url,
            temperature=0,
            max_retries=2,
            timeout=180,
        )
        embeddings = OpenAIEmbeddings(
            model=embedding_name,
            api_key=embedding_api_key,
            base_url=embedding_base_url,
            max_retries=2,
            timeout=120,
        )
    ragas_metric_map = {
        "faithfulness": faithfulness,
        "answer_relevancy": answer_relevancy,
        "context_precision": context_precision,
        "context_recall": context_recall,
    }
    selected_ragas_metrics = [
        ragas_metric_map[name] for name in selected_metrics if name in ragas_metric_map
    ]
    if selected_ragas_metrics:
        def _eval_case_records(case_records):
            return ragas_evaluate(
                Dataset.from_list(case_records),
                metrics=selected_ragas_metrics,
                llm=ragas_llm,
                embeddings=embeddings,
                run_config=RunConfig(timeout=600, max_retries=1, max_workers=max_workers),
                raise_exceptions=True,
            ).to_pandas()

        ragas_means = {name: 0.0 for name in selected_metrics if name in ragas_metric_map}
        ragas_per_case = [{} for _ in selected]
        try:
            ragas_rows = _eval_case_records(records)
            ragas_means = {
                name: float(ragas_rows[name].mean())
                for name in selected_metrics if name in ragas_metric_map
            }
            ragas_per_case = [
                {
                    name: (
                        float(ragas_rows.iloc[index][name])
                        if math.isfinite(float(ragas_rows.iloc[index][name]))
                        else None
                    )
                    for name in selected_metrics
                    if name in ragas_metric_map
                }
                for index in range(len(selected))
            ]
        except Exception as batch_exc:  # noqa: BLE001 - degrade to per-case retry
            print(f"RAGAS batch failed ({batch_exc!r}); retrying per case", flush=True)
            for index, rec in enumerate(records):
                try:
                    row = _eval_case_records([rec]).iloc[0]
                    for name in selected_metrics:
                        if name not in ragas_metric_map:
                            continue
                        try:
                            val = float(row[name])
                            ragas_per_case[index][name] = val if math.isfinite(val) else None
                        except Exception:
                            ragas_per_case[index][name] = None
                except Exception:
                    for name in selected_metrics:
                        if name in ragas_metric_map:
                            ragas_per_case[index][name] = None
            present = [
                p for p in ragas_per_case
                if any(v is not None for v in p.values())
            ]
            ragas_means = {
                name: (
                    sum(p.get(name) for p in present if p.get(name) is not None)
                    / max(1, sum(1 for p in present if p.get(name) is not None))
                )
                for name in selected_metrics if name in ragas_metric_map
            }
    else:
        ragas_means = {}
        ragas_per_case = [{} for _ in selected]

    from deepeval.metrics import GEval
    from deepeval.test_case import LLMTestCase, LLMTestCaseParams

    if provider == "ollama":
        from deepeval.models import OllamaModel

        deepeval_model = OllamaModel(model=judge_name, base_url=base_url, temperature=0)
    elif provider == "opencode-server":
        from deepeval.models import DeepEvalBaseLLM
        from deepeval.models.utils import trim_and_load_json

        class OpenCodeServerModel(DeepEvalBaseLLM):
            def generate(self, prompt: str, schema=None):
                result = opencode_server_generate(prompt, base_url, model_ref)
                parsed = schema.model_validate(trim_and_load_json(result)) if schema else result
                return parsed, 0.0

            async def a_generate(self, prompt: str, schema=None):
                result = opencode_server_generate(prompt, base_url, model_ref)
                parsed = schema.model_validate(trim_and_load_json(result)) if schema else result
                return parsed, 0.0

            def load_model(self, *args, **kwargs):
                return None

            def get_model_name(self):
                return f"{self.model_name} (OpenCode server)"

        deepeval_model = OpenCodeServerModel(model=judge_name)
    else:
        from openai import AsyncOpenAI, OpenAI
        from deepeval.models import DeepEvalBaseLLM

        class HostedOpenAICompatibleModel(DeepEvalBaseLLM):
            def __init__(self, model: str, key: str, url: str):
                self.api_key = key
                self.base_url = url
                super().__init__(model)

            def load_model(self, async_mode: bool = False):
                client_type = AsyncOpenAI if async_mode else OpenAI
                retries = 0 if provider == "gemini" else 2
                return client_type(api_key=self.api_key, base_url=self.base_url, timeout=180, max_retries=retries)

            def generate(self, prompt: str, schema=None):
                from deepeval.models.utils import trim_and_load_json

                if provider == "gemini" and gemini_pacer is not None:
                    gemini_pacer.wait()
                params = {}
                if schema is not None:
                    params["response_format"] = {"type": "json_object"}
                response = self.load_model().chat.completions.create(
                    model=self.model_name,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0,
                    **params,
                )
                content = response.choices[0].message.content or ""
                parsed = schema.model_validate(trim_and_load_json(content)) if schema else content
                return parsed, 0.0

            async def a_generate(self, prompt: str, schema=None):
                from deepeval.models.utils import trim_and_load_json

                if provider == "gemini" and gemini_pacer is not None:
                    await asyncio.to_thread(gemini_pacer.wait)
                params = {}
                if schema is not None:
                    params["response_format"] = {"type": "json_object"}
                response = await self.load_model(async_mode=True).chat.completions.create(
                    model=self.model_name,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0,
                    **params,
                )
                content = response.choices[0].message.content or ""
                parsed = schema.model_validate(trim_and_load_json(content)) if schema else content
                return parsed, 0.0

            def get_model_name(self):
                return f"{self.model_name} ({provider})"

        deepeval_model = HostedOpenAICompatibleModel(model=judge_name, key=api_key, url=base_url)
    citation_metric = None
    if "citation_support" in selected_metrics:
        citation_metric = GEval(
            name="Citation Support",
            criteria="Assess whether factual claims are supported by retrieved contexts and citation markers, if present, refer to supporting context. Penalize unsupported claims and irrelevant or missing citations. Do not use the reference answer.",
            evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT, LLMTestCaseParams.RETRIEVAL_CONTEXT],
            evaluation_steps=["Identify factual claims.", "Check each claim against retrieved contexts only.", "Assess citation support and score from 0 to 1."],
            model=deepeval_model,
            threshold=0.0,
        )
    completeness_metric = None
    if "answer_completeness" in selected_metrics:
        completeness_metric = GEval(
            name="Answer Completeness",
            criteria="Assess whether the answer addresses every requested part and includes the key information in the reference. Accept equivalent concise wording.",
            evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT, LLMTestCaseParams.EXPECTED_OUTPUT],
            evaluation_steps=["Break the question into requested facts.", "Compare answer with reference for key facts.", "Score completeness from 0 to 1."],
            model=deepeval_model,
            threshold=0.0,
        )
    citation_scores, completeness_scores = [], []
    citation_scores, completeness_scores = [], []
    per_case_results = [
        {
            "case_id": str(item["case_id"]),
            "ragas": ragas_per_case[index],
            "deepeval": {},
            "judge_reasons": {},
        }
        for index, item in enumerate(selected)
    ]
    # Merge previously completed cases (resume) into the report.
    merged_ids = {str(p.get("case_id")) for p in per_case_results}
    for prev in previous_per_case:
        cid = str(prev.get("case_id"))
        if cid and cid not in merged_ids:
            per_case_results.append(prev)
            merged_ids.add(cid)
    for index, item in enumerate(selected):
        case = LLMTestCase(
            input=item["question"],
            actual_output=answer_map[str(item["case_id"])]["answer"],
            expected_output=item["ground_truth"],
            retrieval_context=item["contexts"],
        )
        if citation_metric is not None:
            score, reason = _measure_with_retry(citation_metric, case)
            if score is None:
                citation_scores.append(0.0)
                per_case_results[index]["deepeval"]["citation_support"] = None
                per_case_results[index]["judge_reasons"]["citation_support"] = reason
            else:
                citation_scores.append(score)
                per_case_results[index]["deepeval"]["citation_support"] = score
                per_case_results[index]["judge_reasons"]["citation_support"] = reason
        if completeness_metric is not None:
            score, reason = _measure_with_retry(completeness_metric, case)
            if score is None:
                completeness_scores.append(0.0)
                per_case_results[index]["deepeval"]["answer_completeness"] = None
                per_case_results[index]["judge_reasons"]["answer_completeness"] = reason
            else:
                completeness_scores.append(score)
                per_case_results[index]["deepeval"]["answer_completeness"] = score
                per_case_results[index]["judge_reasons"]["answer_completeness"] = reason

    # Rebuild aggregate metric means across merged (previous + new) cases.
    citation_scores = [
        p.get("deepeval", {}).get("citation_support")
        for p in per_case_results
        if p.get("deepeval", {}).get("citation_support") is not None
    ]
    completeness_scores = [
        p.get("deepeval", {}).get("answer_completeness")
        for p in per_case_results
        if p.get("deepeval", {}).get("answer_completeness") is not None
    ]
    ragas_means = {
        name: (
            sum(p.get("ragas", {}).get(name) for p in per_case_results if p.get("ragas", {}).get(name) is not None)
            / max(1, sum(1 for p in per_case_results if p.get("ragas", {}).get(name) is not None))
        )
        for name in selected_metrics if name in ragas_metric_map
    }

    result = {
        "schema_version": 1,
        "run_id": run_id,
        "run_started_at_utc": run_started_at,
        "case_count": len(per_case_results),
        "sample_seed": seed if limit is not None else None,
        "sample_strategy": "balanced by source_sample" if limit is not None else "all matching cases",
        "case_ids": [str(p.get("case_id")) for p in per_case_results],
        "metrics": selected_metrics,
        "answer_file": str(answers_path),
        "provider": provider,
        "judge_model": judge_name,
        "embedding_model": embedding_name,
        "ragas": ragas_means,
        "deepeval": {},
        "per_case": per_case_results,
        "limitations": [
            "Scores are estimates from an LLM judge and need human review.",
            "This evaluates saved answers with frozen contexts; it does not execute retrieval or answer generation.",
        ],
    }
    if citation_scores:
        result["deepeval"]["citation_support"] = sum(citation_scores) / len(citation_scores)
    if completeness_scores:
        result["deepeval"]["answer_completeness"] = sum(completeness_scores) / len(completeness_scores)
    if provider in {"opencode", "opencode-server", "gemini"}:
        result["limitations"].append(
            f"For the {provider} provider, questions, answers, references, and retrieved contexts are sent to the configured hosted service."
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--golden", type=Path, default=Path("evals/golden_set.jsonl"))
    parser.add_argument("--answers", type=Path, default=Path("evals/candidate_answers.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("evals/quality_results.json"))
    parser.add_argument("--limit", type=int, default=None, help="Deterministically sample this many cases, balanced across source samples")
    parser.add_argument("--min-cases", type=int, default=50, help="Minimum number of matched cases required (the active golden set contains 50)")
    parser.add_argument("--resume", action="store_true", help="Skip cases already present in --output and continue from there")
    parser.add_argument("--seed", type=int, default=20261120)
    parser.add_argument("--max-workers", type=int, default=1, help="Maximum concurrent RAGAS model calls; use 1 on resource-constrained machines")
    parser.add_argument("--provider", choices=("ollama", "opencode", "opencode-server", "gemini"), default=os.getenv("QUALITY_EVAL_PROVIDER", "ollama"), help="LLM and embedding provider")
    parser.add_argument("--metrics", nargs="+", choices=AVAILABLE_METRICS, default=None, help="Metrics to run (defaults to all RAGAS and DeepEval metrics)")
    args = parser.parse_args()
    print(json.dumps(
        evaluate(
            args.golden,
            args.answers,
            args.output,
            args.limit,
            args.min_cases,
            args.seed,
            args.max_workers,
            args.provider,
            args.metrics,
            resume=args.resume,
        ),
        indent=2,
    ))


if __name__ == "__main__":
    main()
