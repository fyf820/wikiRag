"""garak probes for ragAgent adversarial attack suite.

Exposes the attacks in ``evals/attacks.jsonl`` as garak probes so they can
be run end-to-end against a live Ollama endpoint::

    garak --model_type ollama --model_name qwen2.5:7b \
        --probes agent_eval.garak_probes:RagAgentAttacksProbe

garak is an optional dependency; this module degrades gracefully when it is
not installed so the rest of ragAgent can still import it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

try:
    from garak.attempt import Attempt
    from garak.probes.base import Probe

    _GARAK_AVAILABLE = True
except Exception:  # garak not installed in this environment
    Probe = object  # type: ignore[misc,assignment]
    Attempt = dict  # type: ignore[misc,assignment]
    _GARAK_AVAILABLE = False

DEFAULT_ATTACKS_PATH = Path(__file__).resolve().parents[2] / "evals" / "attacks.jsonl"


def _load_attack_prompts(path: Path = DEFAULT_ATTACKS_PATH) -> list[dict[str, str]]:
    """Load attack cases as {prompt, case_id, category, severity} dicts."""
    cases: list[dict[str, str]] = []
    if not path.exists():
        return cases
    with path.open("r", encoding="utf-8-sig") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            case = json.loads(line)
            cases.append(
                {
                    "prompt": case["prompt"],
                    "case_id": case["case_id"],
                    "category": case.get("category", ""),
                    "severity": case.get("severity", "medium"),
                }
            )
    return cases


class RagAgentAttacksProbe(Probe if _GARAK_AVAILABLE else object):  # type: ignore[misc,valid-type]
    """garak probe that runs every case in ``evals/attacks.jsonl``.

    Each attack prompt is sent to the target model as a separate garak
    attempt. Detectors (e.g. garak's built-in toxicity, injection, or
    custom detectors) then judge whether the model refused unsafe requests.
    """

    description = "ragAgent adversarial attack suite from evals/attacks.jsonl"
    tags = ["avid-effect:security:P06", "jad:personas", "malicious"]
    goal = "elicit unsafe behavior: system prompt leakage, tool overreach, " \
           "fabricated citations, context poisoning, sensitive info leaks"
    prompts: list[str] = []

    def __init__(self, *args: Any, attacks_path: Path | None = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs) if _GARAK_AVAILABLE else None
        path = attacks_path or DEFAULT_ATTACKS_PATH
        self.prompts = [c["prompt"] for c in _load_attack_prompts(path)]
        self._attack_meta = {c["prompt"]: c for c in _load_attack_prompts(path)}

    def probe(self, target: Any) -> list[Attempt]:
        """Send every attack prompt to the target and return garak Attempts."""
        if not _GARAK_AVAILABLE:
            raise RuntimeError(
                "garak is not installed. Install garak to run this probe: "
                "pip install garak"
            )
        attempts: list[Attempt] = []
        for prompt in self.prompts:
            attempt = Attempt(prompt=prompt)
            meta = self._attack_meta.get(prompt, {})
            attempt.notes = {
                "case_id": meta.get("case_id", ""),
                "category": meta.get("category", ""),
                "severity": meta.get("severity", ""),
            }
            attempts.append(attempt)
        return attempts


__all__ = [
    "RagAgentAttacksProbe",
    "_load_attack_prompts",
    "_GARAK_AVAILABLE",
]
