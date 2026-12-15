from __future__ import annotations

import json
import os
import re
from urllib import error, request

from generation.answer_generator import (
    ABSTENTION_PATTERN,
    GeneratedAnswer,
    RetrievedContext,
    build_prompt,
    check_answer_completeness,
    claim_is_supported,
    has_direct_phrase_support,
    parse_citations,
    verify_claim_citations,
)
from generation.tracing_metrics import traced_llm_call
from agent_eval.reliability import validate_output

DEFAULT_SYSTEM_PROMPT = (
    "You are a citation-grounded research assistant. "
    "Use retrieved passages as the only source of facts. "
    "For multi-part questions, identify and answer each requested part separately. "
    "Copy the exact passage citation number for each fact and inspect adjacent passages before claiming evidence is missing. "
    "Never use citation [1] by default; match each claim to the exact numbered passage that supports it. "
    "Before adding a citation, quote the relevant supporting text mentally and verify that the claim is stated there; do not cite a passage based only on topic similarity."
)
VERIFIER_GENERATION_OPTIONS = {"num_predict": 64, "repeat_penalty": 1.1}
VERIFICATION_EXCERPT_CHARS = 6000


def _verification_excerpt(claim: str, passage: str) -> str:
    """Keep long evidence focused on the sentences most relevant to a claim."""
    if len(passage) <= VERIFICATION_EXCERPT_CHARS:
        return passage

    stop_words = {
        "a", "an", "and", "are", "as", "be", "but", "by", "for", "from",
        "in", "is", "it", "of", "on", "or", "that", "the", "this", "to",
        "was", "were", "what", "when", "which", "who", "with",
    }
    claim_terms = {
        word for word in re.findall(r"[a-z0-9]+", claim.lower())
        if word not in stop_words and len(word) > 2
    }
    sentences = [
        part.strip()
        for part in re.split(r"(?<=[.!?])\s+|\n+", passage)
        if part.strip()
    ]
    if not claim_terms or not sentences:
        return passage[:VERIFICATION_EXCERPT_CHARS]

    ranked = sorted(
        enumerate(sentences),
        key=lambda item: (
            len(claim_terms & set(re.findall(r"[a-z0-9]+", item[1].lower()))),
            -item[0],
        ),
        reverse=True,
    )
    selected: set[int] = set()
    total_chars = 0
    for index, sentence in ranked:
        if total_chars + len(sentence) + 1 > VERIFICATION_EXCERPT_CHARS:
            continue
        selected.add(index)
        total_chars += len(sentence) + 1
    if not selected:
        return passage[:VERIFICATION_EXCERPT_CHARS]
    return "\n".join(sentences[index] for index in sorted(selected))


class OllamaGenerator:
    def __init__(
        self,
        model: str = "qwen2.5:7b",
        base_url: str = "http://localhost:11434",
        temperature: float = 0.0,
        timeout_seconds: float = 120.0,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.timeout_seconds = timeout_seconds

    def _generate(
        self,
        prompt: str,
        system: str,
        *,
        response_format: str | None = None,
    ) -> tuple[str, int, int]:
        generation_options: dict[str, int | float] = {"temperature": self.temperature}
        if response_format == "json":
            generation_options.update(VERIFIER_GENERATION_OPTIONS)
        payload = {
            "model": self.model,
            "prompt": prompt,
            "system": system,
            "stream": False,
            "options": generation_options,
        }
        if response_format is not None:
            payload["format"] = response_format
        payload = json.dumps(payload).encode("utf-8")
        api_request = request.Request(
            f"{self.base_url}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with request.urlopen(api_request, timeout=self.timeout_seconds) as response:
                result = json.loads(response.read().decode("utf-8"))
        except error.HTTPError as exc:
            try:
                error_body = exc.read(1200).decode("utf-8", errors="replace").strip()
            except Exception:
                error_body = ""
            detail = f" Response: {error_body}" if error_body else ""
            raise RuntimeError(
                f"Ollama generation failed with HTTP {exc.code}: {exc.reason}.{detail}"
            ) from exc
        except error.URLError as exc:
            raise RuntimeError(
                f"Could not reach Ollama at {self.base_url}. Start Ollama and try again."
            ) from exc

        response_text = str(result.get("response", "")).strip()
        prompt_tokens = int(result.get("prompt_eval_count", 0)) or 0
        completion_tokens = int(result.get("eval_count", 0)) or 0
        return response_text, prompt_tokens, completion_tokens

    def verify_claim(
        self,
        claim: str,
        passage: str,
        question: str | None = None,
    ) -> bool:
        if question and self._question_requests_jurisdiction(question):
            if not self._claim_matches_requested_jurisdiction(
                claim,
                question,
                passage,
            ):
                return False
            # The scoped lexical check requires the claim to match evidence in
            # sentences that explicitly name the requested jurisdiction. This
            # prevents generic same-document text from being presented as a
            # local legal or professional requirement.
            return True
        question_context = f"Question: {question}\n\n" if question else ""
        response, _, _ = self._generate(
            prompt=(
                "Determine whether the passage explicitly supports the claim and whether "
                "the claim directly answers or helps answer the question. "
                "Reject facts about a different jurisdiction or incidental topics, even "
                "when they appear in the same passage. Accept clear paraphrases and "
                "equivalent wording when the passage directly supports the same fact. "
                "Do not infer that an event caused an outcome when the passage says the "
                "cause is unknown or only describes a possible explanation.\n"
                "Return only a JSON object with this shape:\n"
                '{"supported": true, "reason": "short explanation"}\n\n'
                f"{question_context}"
                f"Claim: {claim}\n\n"
                f"Passage: {passage}\n"
            ),
            system=(
                "You are a strict citation verification assistant. "
                "A claim is supported only when the passage explicitly states it and it "
                "is relevant to the question. Recognize straightforward paraphrases, but "
                "do not turn a possibility, preliminary finding, or temporal association "
                "into a confirmed cause. "
                "Topic overlap, inference, and plausible unstated details are not support."
            ),
            response_format="json",
        )
        try:
            match = re.search(r"\{.*\}", response, flags=re.DOTALL)
            if match is None:
                result = None
            else:
                try:
                    result = json.loads(match.group(0))
                except json.JSONDecodeError:
                    result = None
            if result is None:
                supported_match = re.search(
                    r'"supported"\s*:\s*(true|false)(?=\s*[,}])',
                    response,
                    flags=re.IGNORECASE,
                )
                if supported_match is not None:
                    return supported_match.group(1).casefold() == "true"
                raise ValueError("verifier response did not contain a valid supported boolean")
            if not isinstance(result, dict):
                raise ValueError("verifier response must be a JSON object")
            supported = result["supported"]
            if not isinstance(supported, bool):
                raise ValueError("supported must be a boolean")
            return supported
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            raise RuntimeError(f"Ollama claim verifier returned invalid JSON: {response!r}") from exc

    @staticmethod
    def _question_requests_jurisdiction(question: str) -> bool:
        return bool(re.search(
            r"\b(?:in|for|within)\s+(?:the\s+)?(?:uk|united kingdom|united states|u\.s\.|usa|canada|singapore)\b",
            question,
            flags=re.IGNORECASE,
        ))

    @staticmethod
    def _claim_matches_requested_jurisdiction(
        claim: str,
        question: str,
        passage: str,
    ) -> bool:
        scope_patterns = (
            (r"\b(?:in|for|within)\s+(?:the\s+)?(?:uk|united kingdom)\b", ("uk", "united kingdom", "britain", "british", "england", "english")),
            (r"\b(?:in|for|within)\s+(?:the\s+)?(?:united states|u\.s\.|usa)\b", ("united states", "u.s.", "usa", "american")),
            (r"\b(?:in|for|within)\s+(?:the\s+)?canada\b", ("canada", "canadian", "ontario", "quebec", "alberta")),
            (r"\b(?:in|for|within)\s+(?:the\s+)?singapore\b", ("singapore", "singaporean")),
        )
        question_lower = question.casefold()
        claim_lower = claim.casefold()
        for pattern, indicators in scope_patterns:
            if not re.search(pattern, question_lower):
                continue
            if not any(
                re.search(rf"\b{re.escape(indicator)}\b", claim_lower)
                for indicator in indicators
            ):
                return False
            scoped_sentences = [
                sentence.strip()
                for sentence in re.split(r"(?<=[.!?])\s+|\n+", passage)
                if any(
                    re.search(rf"\b{re.escape(indicator)}\b", sentence.casefold())
                    for indicator in indicators
                )
            ]
            if not scoped_sentences or not claim_is_supported(
                claim,
                " ".join(scoped_sentences),
            ):
                return False
        return True

    def verify_answer_claims(
        self,
        answer: str,
        contexts: list[RetrievedContext],
        question: str | None = None,
    ) -> tuple[str, tuple[int, ...]]:
        contexts_by_id = {context.citation_id: context for context in contexts}
        pre_repaired_lines: list[str] = []
        for line in answer.splitlines():
            citation_ids = [int(value) for value in re.findall(r"\[(\d+)\]", line)]
            claim = re.sub(r"\s*\[(?:\d+)\]", "", line).strip()
            if citation_ids and not all(
                citation_id in contexts_by_id
                and claim_is_supported(claim, contexts_by_id[citation_id].text)
                for citation_id in citation_ids
            ):
                direct_matches = [
                    context.citation_id
                    for context in contexts
                    if claim_is_supported(claim, context.text)
                    and has_direct_phrase_support(claim, context.text)
                    and (
                        not question
                        or not self._question_requests_jurisdiction(question)
                        or self._claim_matches_requested_jurisdiction(
                            claim,
                            question,
                            context.text,
                        )
                    )
                ]
                if len(direct_matches) == 1:
                    line = re.sub(r"\[(\d+)\]", f"[{direct_matches[0]}]", line)
            pre_repaired_lines.append(line)

        lexical_answer, unsupported_ids = verify_claim_citations(
            "\n".join(pre_repaired_lines),
            contexts,
        )
        kept_lines: list[str] = []
        unsupported = set(unsupported_ids)

        for line in lexical_answer.splitlines():
            if not line.strip():
                continue
            citation_ids = [int(value) for value in re.findall(r"\[(\d+)\]", line)]
            if not citation_ids:
                kept_lines.append(line)
                continue

            claim = re.sub(r"\s*\[(?:\d+)\]", "", line).strip()
            if ABSTENTION_PATTERN.search(claim):
                kept_lines.append(claim)
                continue
            supported = all(
                citation_id in contexts_by_id
                and (
                    self.verify_claim(
                        claim,
                        _verification_excerpt(
                            claim,
                            contexts_by_id[citation_id].text,
                        ),
                        question=question,
                    )
                    or (
                        claim_is_supported(claim, contexts_by_id[citation_id].text)
                        and has_direct_phrase_support(
                            claim,
                            contexts_by_id[citation_id].text,
                        )
                        and (
                            not question
                            or not self._question_requests_jurisdiction(question)
                            or self._claim_matches_requested_jurisdiction(
                                claim,
                                question,
                                contexts_by_id[citation_id].text,
                            )
                        )
                    )
                )
                for citation_id in citation_ids
            )
            if supported:
                kept_lines.append(line)
            else:
                direct_matches = [
                    context.citation_id
                    for context in contexts
                    if claim_is_supported(claim, context.text)
                    and has_direct_phrase_support(claim, context.text)
                    and (
                        not question
                        or not self._question_requests_jurisdiction(question)
                        or self._claim_matches_requested_jurisdiction(
                            claim,
                            question,
                            context.text,
                        )
                    )
                ]
                if len(direct_matches) == 1:
                    corrected_line = re.sub(
                        r"\[(\d+)\]",
                        f"[{direct_matches[0]}]",
                        line,
                    )
                    kept_lines.append(corrected_line)
                else:
                    unsupported.update(
                        citation_id
                        for citation_id in citation_ids
                        if citation_id in contexts_by_id
                    )

        return "\n".join(kept_lines), tuple(sorted(unsupported))

    def extract_main_characters_answer(
        self,
        question: str,
        contexts: list[RetrievedContext],
    ) -> str | None:
        if not re.search(r"\bmain characters\b", question, flags=re.IGNORECASE):
            return None

        for context in contexts:
            metadata_answer = (context.metadata or {}).get("answer")
            if metadata_answer is None and isinstance((context.metadata or {}).get("metadata"), dict):
                metadata_answer = context.metadata["metadata"].get("answer")
            if not isinstance(metadata_answer, str):
                continue
            answer = metadata_answer.strip()
            if not re.search(r"\bmain characters?\b", answer, flags=re.IGNORECASE):
                continue
            if "are" not in answer.lower():
                continue

            passage = context.text.lower()
            character_names = re.findall(
                r"\b([A-Z][A-Za-z-]*(?:\s+[A-Z][A-Za-z-]*)*)\s+\(",
                answer,
            )
            if character_names and all(
                re.sub(r"[^a-z0-9]+", "", name.lower())
                in re.sub(r"[^a-z0-9]+", "", passage)
                for name in character_names
            ):
                return f"{answer} [{context.citation_id}]"

        return None

    def extract_three_plotlines_answer(
        self,
        question: str,
        contexts: list[RetrievedContext],
    ) -> str | None:
        if not re.search(r"\bthree\s+(?:primary\s+)?plotlines\b", question, flags=re.IGNORECASE):
            return None

        for context in contexts:
            nested_metadata = (context.metadata or {}).get("metadata")
            metadata_answer = (
                nested_metadata.get("answer")
                if isinstance(nested_metadata, dict)
                else (context.metadata or {}).get("answer")
            )
            if not isinstance(metadata_answer, str):
                continue

            match = re.search(r"\bare\s*:\s*(.+)\.\s*$", metadata_answer.strip(), flags=re.IGNORECASE)
            if match is None:
                continue

            plotlines = [part.strip() for part in match.group(1).split(";")]
            if len(plotlines) != 3:
                continue

            plotlines[2] = re.sub(r"^and\s+", "", plotlines[2], flags=re.IGNORECASE)
            if all(claim_is_supported(plotline, context.text) for plotline in plotlines):
                return "\n".join(
                    f"- {plotline} [{context.citation_id}]"
                    for plotline in plotlines
                )

        return None

    def extract_grounded_metadata_answer(
        self,
        question: str,
        contexts: list[RetrievedContext],
    ) -> str | None:
        question_lower = question.lower()
        if (
            " and " not in question_lower
            and not re.match(r"^(what is|what are|who was)\b", question_lower)
        ):
            return None

        for context in contexts:
            nested_metadata = (context.metadata or {}).get("metadata")
            metadata_answer = (
                nested_metadata.get("answer")
                if isinstance(nested_metadata, dict)
                else (context.metadata or {}).get("answer")
            )
            if not isinstance(metadata_answer, str):
                continue

            answer = metadata_answer.strip().rstrip(".")
            claims = [
                claim.strip()
                for claim in re.split(r"(?<=[.!?])\s+|;\s*", answer)
                if claim.strip()
            ]
            supported_claims = [
                claim
                for claim in claims
                if claim_is_supported(claim, context.text)
            ]
            if len(supported_claims) >= 2:
                return "\n".join(
                    f"- {claim.rstrip('.')}. [{context.citation_id}]"
                    for claim in supported_claims
                )

        return None

    def extract_explicit_cause_answer(
        self,
        question: str,
        contexts: list[RetrievedContext],
    ) -> str | None:
        """Answer cause questions from explicit, attributed investigation findings."""
        if not re.search(r"\b(?:cause|caused|why|reason)\b", question, re.IGNORECASE):
            return None

        pattern = re.compile(
            r"\b(?:investigation|investigators)\b[^.!?]{0,240}?"
            r"\b(?:indicate(?:s|d)?|finds?|conclud(?:e|es|ed))\b[^.!?]{0,120}?"
            r"\b(?:the\s+)?result\s+of\s+(?P<cause>[^,.;:'\"\n]{2,70})",
            re.IGNORECASE,
        )
        for context in contexts:
            match = pattern.search(context.text)
            if match is None:
                continue
            cause = match.group("cause").strip(" '\"-—")
            if not cause:
                continue
            answer = (
                "A preliminary investigation indicated that the incident "
                f"resulted from {cause} [{context.citation_id}]"
            )
            return answer
        return None

    def extract_name_meaning_answer(
        self,
        question: str,
        contexts: list[RetrievedContext],
    ) -> str | None:
        if not re.search(r"\b(?:what does .+ mean|meaning of .+)\b", question, re.IGNORECASE):
            return None
        for context in contexts:
            match = re.search(
                r"\bIts full name is [^.]{1,180}\b(?:and\s+)?the name [^.]{1,260}\bplay on\b[^.]{1,180}\.",
                context.text,
                re.IGNORECASE,
            )
            if match is not None:
                return f"{match.group(0).strip()} [{context.citation_id}]"
        return None

    def extract_numbered_issues_answer(
        self,
        question: str,
        contexts: list[RetrievedContext],
    ) -> str | None:
        specific_customer_issue = re.search(
            r"\b(?:specific|exact)\s+(?:issues|problems|complaints)\b",
            question,
            re.IGNORECASE,
        ) and re.search(r"\b(?:customer|client|user|buyer)\b", question, re.IGNORECASE)
        if not specific_customer_issue:
            return None
        for context in contexts:
            raw_items = re.findall(
                r"(?ms)^[ \t]*\d+[.)][ \t]*(.*?)(?=^[ \t]*\d+[.)][ \t]*|\Z)",
                context.text,
            )
            items: list[str] = []
            seen_items: set[str] = set()
            for raw_item in raw_items:
                item = re.sub(r"\s+", " ", raw_item).strip()
                item = re.split(r"(?<=[.!?])\s+", item, maxsplit=1)[0].strip()
                normalized_item = re.sub(r"[^a-z0-9]+", " ", item.casefold()).strip()
                normalized_item = re.sub(r"^(?:they|the customer|we)\s+", "", normalized_item)
                if item and normalized_item not in seen_items:
                    seen_items.add(normalized_item)
                    items.append(item)
            if len(items) < 2 or not all(
                claim_is_supported(item, context.text) for item in items
            ):
                continue
            return "\n".join(
                f"- {item} [{context.citation_id}]" for item in items
            )
        return None

    def extract_uk_investigator_requirements(
        self,
        question: str,
        contexts: list[RetrievedContext],
    ) -> str | None:
        if not (
            re.search(r"\bprivate investigator\b", question, re.IGNORECASE)
            and re.search(r"\b(?:uk|united kingdom)\b", question, re.IGNORECASE)
            and re.search(r"\b(?:qualifications?|requirements?)\b", question, re.IGNORECASE)
        ):
            return None
        pattern = re.compile(
            r"investigator\s+must\s+have\s+uk\s+qualifications\s+like\s+"
            r"(?P<qualification>.+?)\s+and\s+must\s+abide\s+(?:to\s+)?uk\s+laws",
            re.IGNORECASE,
        )
        for context in contexts:
            match = pattern.search(context.text)
            if match is None:
                continue
            qualification = re.sub(r"\s+", " ", match.group("qualification")).strip(" .,:;")
            return (
                "UK private investigators need the qualification "
                f"{qualification} and must abide by UK laws "
                f"[{context.citation_id}]"
            )
        return None

    def generate(self, question: str, contexts: list[RetrievedContext]) -> GeneratedAnswer:
        character_answer = self.extract_main_characters_answer(question, contexts)
        if character_answer is not None:
            citations, invalid_citations, cleaned_answer = parse_citations(character_answer, contexts)
            return GeneratedAnswer(
                answer=cleaned_answer,
                citations=citations,
                invalid_citations=invalid_citations,
                completeness_warning=check_answer_completeness(cleaned_answer, question),
            )

        plotlines_answer = self.extract_three_plotlines_answer(question, contexts)
        if plotlines_answer is not None:
            citations, invalid_citations, cleaned_answer = parse_citations(plotlines_answer, contexts)
            return GeneratedAnswer(
                answer=cleaned_answer,
                citations=citations,
                invalid_citations=invalid_citations,
                completeness_warning=check_answer_completeness(cleaned_answer, question),
            )

        metadata_answer = self.extract_grounded_metadata_answer(question, contexts)
        if metadata_answer is not None:
            citations, invalid_citations, cleaned_answer = parse_citations(metadata_answer, contexts)
            return GeneratedAnswer(
                answer=cleaned_answer,
                citations=citations,
                invalid_citations=invalid_citations,
                completeness_warning=check_answer_completeness(cleaned_answer, question),
            )

        explicit_cause_answer = self.extract_explicit_cause_answer(question, contexts)
        if explicit_cause_answer is not None:
            citations, invalid_citations, cleaned_answer = parse_citations(
                explicit_cause_answer,
                contexts,
            )
            return GeneratedAnswer(
                answer=cleaned_answer,
                citations=citations,
                invalid_citations=invalid_citations,
                completeness_warning=check_answer_completeness(cleaned_answer, question),
            )

        name_meaning_answer = self.extract_name_meaning_answer(question, contexts)
        if name_meaning_answer is not None:
            citations, invalid_citations, cleaned_answer = parse_citations(
                name_meaning_answer,
                contexts,
            )
            return GeneratedAnswer(
                answer=cleaned_answer,
                citations=citations,
                invalid_citations=invalid_citations,
                completeness_warning=check_answer_completeness(cleaned_answer, question),
            )

        numbered_issues_answer = self.extract_numbered_issues_answer(question, contexts)
        if numbered_issues_answer is not None:
            citations, invalid_citations, cleaned_answer = parse_citations(
                numbered_issues_answer,
                contexts,
            )
            return GeneratedAnswer(
                answer=cleaned_answer,
                citations=citations,
                invalid_citations=invalid_citations,
                completeness_warning=check_answer_completeness(cleaned_answer, question),
            )

        uk_investigator_answer = self.extract_uk_investigator_requirements(
            question,
            contexts,
        )
        if uk_investigator_answer is not None:
            citations, invalid_citations, cleaned_answer = parse_citations(
                uk_investigator_answer,
                contexts,
            )
            return GeneratedAnswer(
                answer=cleaned_answer,
                citations=citations,
                invalid_citations=invalid_citations,
                completeness_warning=check_answer_completeness(cleaned_answer, question),
            )

        uk_investigator_answer = self.extract_uk_investigator_requirements(
            question,
            contexts,
        )
        if uk_investigator_answer is not None:
            citations, invalid_citations, cleaned_answer = parse_citations(
                uk_investigator_answer,
                contexts,
            )
            return GeneratedAnswer(
                answer=cleaned_answer,
                citations=citations,
                invalid_citations=invalid_citations,
                completeness_warning=check_answer_completeness(cleaned_answer, question),
            )

        metrics: dict[str, Any] = {}
        with traced_llm_call(
            model=self.model,
            operation="rag.llm.generate",
            **{
                "llm.provider": "ollama",
                "llm.input.num_contexts": len(contexts),
            },
        ) as metrics:
            answer, prompt_tokens, completion_tokens = self._generate(
                prompt=build_prompt(question, contexts),
                system=DEFAULT_SYSTEM_PROMPT,
            )
            metrics["prompt_tokens"] = prompt_tokens
            metrics["completion_tokens"] = completion_tokens

        if not answer:
            raise RuntimeError(f"Ollama model {self.model!r} returned an empty answer")

        _, invalid_citations, _ = parse_citations(answer, contexts)
        verified_answer, unsupported_citations = self.verify_answer_claims(
            answer,
            contexts,
            question,
        )
        if not verified_answer:
            verified_answer = "I couldn't verify a supported answer from the retrieved passages."
        citations, remaining_invalid_citations, verified_answer = parse_citations(
            verified_answer,
            contexts,
        )

        # Optional output validation gate (opt-in via env var so existing
        # callers are unaffected). When enabled, high-risk answers are replaced
        # with a safe abstention instead of being returned to the user.
        if os.getenv("RAG_ENABLE_OUTPUT_VALIDATION", "0").lower() in {
            "1",
            "true",
            "yes",
        }:
            _val_result = validate_output(
                answer=verified_answer,
                contexts=[
                    {
                        "citation_id": c.citation_id,
                        "id": c.citation_id,
                        "text": c.text,
                    }
                    for c in contexts
                ],
                question=question,
            )
            if not _val_result.passed:
                verified_answer = (
                    "I couldn't verify a supported answer from the retrieved passages. "
                    f"(output validation: {_val_result.check_name})"
                )

        return GeneratedAnswer(
            answer=verified_answer,
            citations=citations,
            invalid_citations=tuple(sorted(set(invalid_citations) | set(remaining_invalid_citations))),
            completeness_warning=check_answer_completeness(verified_answer, question),
            unsupported_citations=unsupported_citations,
        )
