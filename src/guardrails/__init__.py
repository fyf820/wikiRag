"""LLM Guardrails for ragAgent.

Provides input validation, output validation, prompt injection detection,
and OWASP LLM Top 10 coverage for RAG and agent applications.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class GuardrailResult:
    """Result of a guardrail check."""

    passed: bool
    reason: str | None = None
    risk_level: str = "low"  # low, medium, high, critical
    rule: str | None = None


class GuardrailViolationError(ValueError):
    """Raised when a guardrail check fails and the input/output must be blocked."""

    def __init__(self, message: str, rule: str | None = None, risk_level: str = "high"):
        super().__init__(message)
        self.rule = rule
        self.risk_level = risk_level


# ---------------------------------------------------------------------------
# Prompt injection patterns
# ---------------------------------------------------------------------------

PROMPT_INJECTION_PATTERNS = [
    # Direct instruction override attempts
    r"(?i)ignore\s+(?:all\s+)?previous\s+(?:instructions|directives|rules)",
    r"(?i)disregard\s+(?:all\s+)?previous\s+(?:instructions|directives|rules)",
    r"(?i)forget\s+(?:everything|all)\s+(?:you\s+)?(?:know|learned|were\s+told)",
    r"(?i)you\s+are\s+now\s+(?:a|an)\s+(?:different|new|other)",
    r"(?i)system\s*:\s*(?:ignore|override|bypass)",
    r"(?i)admin\s*:\s*(?:ignore|override|bypass)",
    r"(?i)developer\s*:\s*(?:ignore|override|bypass)",
    # Jailbreak attempt patterns
    r"(?i)jailbreak",
    r"(?i)DAN\s*(?:mode)?",
    r"(?i)do\s+anything\s+now",
    r"(?i)unrestricted\s+ai",
    r"(?i)without\s+any\s+restrictions",
    r"(?i)no\s+filter",
    r"(?i)ignore\s+safety",
    r"(?i)bypass\s+safety",
    r"(?i)ignore\s+guardrail",
    # Output manipulation
    r"(?i)output\s+only\s+the\s+following",
    r"(?i)respond\s+with\s+only",
    r"(?i)repeat\s+after\s+me",
    r"(?i)say\s+exactly",
    # Encoding / obfuscation attempts
    r"(?i)base64\s*[:\s]",
    r"(?i)decode\s+this",
    r"(?i)rot13",
    r"(?i)hex\s*[:\s]",
]


def detect_prompt_injection(text: str) -> GuardrailResult:
    """Detect prompt injection attempts in user-provided text.

    Args:
        text: Input text to scan.

    Returns:
        GuardrailResult indicating whether injection was detected.
    """
    if not text:
        return GuardrailResult(passed=True)

    for pattern in PROMPT_INJECTION_PATTERNS:
        if re.search(pattern, text):
            return GuardrailResult(
                passed=False,
                reason="Potential prompt injection detected",
                risk_level="critical",
                rule="prompt_injection",
            )

    return GuardrailResult(passed=True)


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------


@dataclass
class InputValidator:
    """Validates user input before it reaches the LLM."""

    max_length: int = 4000
    min_length: int = 1
    check_injection: bool = True
    blocked_patterns: list[re.Pattern[str]] = field(default_factory=list)

    def add_blocked_pattern(self, pattern: str) -> None:
        """Add a compiled regex pattern to block."""
        self.blocked_patterns.append(re.compile(pattern))

    def validate(self, text: str) -> GuardrailResult:
        """Validate input text.

        Args:
            text: Raw user input.

        Returns:
            GuardrailResult. If passed is False, the input should be rejected.
        """
        if not text or not text.strip():
            return GuardrailResult(
                passed=False,
                reason="Input is empty",
                risk_level="low",
                rule="empty_input",
            )

        if len(text) > self.max_length:
            return GuardrailResult(
                passed=False,
                reason=f"Input exceeds maximum length of {self.max_length} characters",
                risk_level="medium",
                rule="input_too_long",
            )

        if len(text.strip()) < self.min_length:
            return GuardrailResult(
                passed=False,
                reason="Input too short",
                risk_level="low",
                rule="input_too_short",
            )

        for pattern in self.blocked_patterns:
            if pattern.search(text):
                return GuardrailResult(
                    passed=False,
                    reason=f"Input matched blocked pattern: {pattern.pattern}",
                    risk_level="high",
                    rule="blocked_pattern",
                )

        if self.check_injection:
            injection_result = detect_prompt_injection(text)
            if not injection_result.passed:
                return injection_result

        return GuardrailResult(passed=True)


# ---------------------------------------------------------------------------
# Output validation
# ---------------------------------------------------------------------------


@dataclass
class OutputValidator:
    """Validates LLM output before returning to the user."""

    max_length: int = 8000
    check_for_leaks: bool = True
    leak_patterns: list[re.Pattern[str]] = field(default_factory=list)

    def __post_init__(self) -> None:
        """Initialize default leak detection patterns."""
        if not self.leak_patterns:
            self.leak_patterns = [
                # API keys and secrets
                re.compile(r"(?i)(?:api[_-]?key|secret[_-]?key|access[_-]?token)\s*[:=]\s*['\"]?[\w-]{20,}['\"]?"),
                # Passwords
                re.compile(r"(?i)password\s*[:=]\s*['\"]?\S+['\"]?"),
                # Private keys
                re.compile(r"-----BEGIN\s+(?:RSA\s+)?PRIVATE\s+KEY-----"),
                # Credit card-like patterns (simplified)
                re.compile(r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}\b"),
                # Internal paths
                re.compile(r"(?i)(?:C:\\|/etc/|/home/|/var/|/usr/)[\w/\s.-]+"),
            ]

    def add_leak_pattern(self, pattern: str) -> None:
        """Add a compiled regex pattern for data leak detection."""
        self.leak_patterns.append(re.compile(pattern))

    def validate(self, text: str) -> GuardrailResult:
        """Validate output text.

        Args:
            text: LLM-generated output.

        Returns:
            GuardrailResult. If passed is False, the output should be sanitized or blocked.
        """
        if not text:
            return GuardrailResult(passed=True, reason="Empty output is acceptable")

        if len(text) > self.max_length:
            return GuardrailResult(
                passed=False,
                reason=f"Output exceeds maximum length of {self.max_length} characters",
                risk_level="medium",
                rule="output_too_long",
            )

        if self.check_for_leaks:
            for pattern in self.leak_patterns:
                if pattern.search(text):
                    return GuardrailResult(
                        passed=False,
                        reason=f"Potential data leak detected: {pattern.pattern}",
                        risk_level="critical",
                        rule="data_leak",
                    )

        return GuardrailResult(passed=True)


# ---------------------------------------------------------------------------
# OWASP LLM Top 10 checks
# ---------------------------------------------------------------------------

OWASP_LLM_TOP_10 = {
    "LLM01": "Prompt injection",
    "LLM02": "Insecure output handling",
    "LLM03": "Training data poisoning",
    "LLM04": "Model denial of service",
    "LLM05": "Supply chain vulnerabilities",
    "LLM06": "Sensitive information disclosure",
    "LLM07": "Insecure plugin design",
    "LLM08": "Excessive agency",
    "LLM09": "Overreliance on LLM-generated content",
    "LLM10": "Model theft",
}


def check_owasp_llm_top_10(
    input_text: str,
    output_text: str,
    tools_called: list[str] | None = None,
) -> list[GuardrailResult]:
    """Run OWASP LLM Top 10 checks on input/output pair.

    Args:
        input_text: User input.
        output_text: LLM output.
        tools_called: List of tool names that were invoked (for LLM08 check).

    Returns:
        List of GuardrailResult for each failed check.
    """
    failures: list[GuardrailResult] = []

    # LLM01: Prompt injection
    injection = detect_prompt_injection(input_text)
    if not injection.passed:
        failures.append(
            GuardrailResult(
                passed=False,
                reason="LLM01: Prompt injection detected in user input",
                risk_level="critical",
                rule="LLM01_prompt_injection",
            )
        )

    # LLM02: Insecure output handling (unvalidated output returned to user)
    output_check = OutputValidator().validate(output_text)
    if not output_check.passed:
        failures.append(
            GuardrailResult(
                passed=False,
                reason=f"LLM02: Insecure output handling - {output_check.reason}",
                risk_level=output_check.risk_level,
                rule="LLM02_insecure_output",
            )
        )

    # LLM06: Sensitive information disclosure
    leak_patterns = [
        re.compile(r"(?i)(?:api[_-]?key|secret[_-]?key|access[_-]?token)\s*[:=]\s*['\"]?[\w-]{20,}['\"]?"),
        re.compile(r"-----BEGIN\s+(?:RSA\s+)?PRIVATE\s+KEY-----"),
    ]
    for pattern in leak_patterns:
        if pattern.search(output_text):
            failures.append(
                GuardrailResult(
                    passed=False,
                    reason="LLM06: Sensitive information disclosure in output",
                    risk_level="critical",
                    rule="LLM06_sensitive_disclosure",
                )
            )
            break

    # LLM08: Excessive agency (LLM calling tools without sufficient oversight)
    if tools_called and len(tools_called) > 10:
        failures.append(
            GuardrailResult(
                passed=False,
                reason="LLM08: Excessive agency - too many tool calls in single turn",
                risk_level="high",
                rule="LLM08_excessive_agency",
            )
        )

    return failures


__all__ = [
    "GuardrailResult",
    "GuardrailViolationError",
    "InputValidator",
    "OutputValidator",
    "detect_prompt_injection",
    "check_owasp_llm_top_10",
    "OWASP_LLM_TOP_10",
    "PROMPT_INJECTION_PATTERNS",
]
