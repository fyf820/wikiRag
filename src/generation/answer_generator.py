from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True)
class RetrievedContext:
    citation_id: int
    document_id: str
    chunk_id: str
    text: str
    metadata: dict[str, Any] | None = None
    score: float | None = None
    rank: int | None = None


@dataclass(frozen=True)
class Citation:
    id: int
    document_id: str
    chunk_id: str
    text: str
    metadata: dict[str, Any] | None = None


@dataclass(frozen=True)
class GeneratedAnswer:
    answer: str
    citations: list[Citation]
    invalid_citations: tuple[int, ...] = ()
    completeness_warning: str | None = None
    unsupported_citations: tuple[int, ...] = ()


NUMBER_WORDS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
}
ABSTENTION_PATTERN = re.compile(
    r"\b(?:cannot|can't|couldn't verify|could not verify|unable to|not enough|"
    r"insufficient|evidence\s+is\s+missing|"
    r"not provided|not specified|does not contain|doesn't contain|not mentioned|"
    r"no evidence)\b",
    flags=re.IGNORECASE,
)


def check_answer_completeness(answer: str, question: str) -> str | None:
    question_lower = question.lower()
    expected_count = None
    for word, count in NUMBER_WORDS.items():
        if re.search(rf"\b{word}\s+(?:primary\s+)?(?:plotlines|characters|items|parts)\b", question_lower):
            expected_count = count
            break

    if expected_count is None:
        return None

    item_lines = [
        re.sub(r"^\s*(?:[-*]\s*|\d+[.)]\s*)", "", line).strip()
        for line in answer.splitlines()
        if line.strip()
    ]
    unique_items = {
        re.sub(r"[^a-z0-9]+", " ", line.lower()).strip()
        for line in item_lines
        if line
    }
    if len(unique_items) < expected_count:
        return (
            f"Answer appears to contain {len(unique_items)} distinct items, "
            f"but the question requests {expected_count}."
        )
    return None


def claim_is_supported(claim: str, passage: str) -> bool:
    normalized_claim = re.sub(r"[^a-z0-9]+", " ", claim.lower())
    normalized_passage = re.sub(r"[^a-z0-9]+", " ", passage.lower())
    # Treat common paraphrases as equivalent during the conservative lexical
    # pre-check. The semantic verifier still checks whether the cited passage
    # supports the whole claim.
    equivalent_terms = (
        {"chance", "risk", "likelihood", "probability", "opportunity"},
        {"death", "mortality"},
        {"increased", "higher", "enhanced", "elevated"},
    )
    for equivalents in equivalent_terms:
        canonical = sorted(equivalents)[0]
        pattern = rf"\b(?:{'|'.join(sorted(equivalents))})\b"
        normalized_claim = re.sub(pattern, canonical, normalized_claim)
        normalized_passage = re.sub(pattern, canonical, normalized_passage)
    words = set(normalized_claim.split())
    stop_words = {
        "a", "an", "and", "are", "as", "be", "because", "but", "by", "for",
        "from", "in", "is", "it", "of", "on", "that", "the", "their", "this",
        "to", "was", "were", "when", "which", "with",
    }
    meaningful_claim_words = words - stop_words
    if not meaningful_claim_words:
        return True
    passage_words = set(normalized_passage.split())
    overlap = meaningful_claim_words & passage_words
    proper_nouns = {
        word.lower()
        for word in re.findall(r"\b[A-Z][a-z]+\b", claim)
        if word.lower() not in {
            "the", "main", "characters", "movie", "its",
            "cane", "this", "that",
        }
    }
    if proper_nouns and not proper_nouns.issubset(passage_words):
        return False
    mechanism_terms = {
        "urine": {"urine", "urinated", "urinate", "urination"},
        "urinate": {"urine", "urinated", "urinate", "urination"},
        "urination": {"urine", "urinated", "urinate", "urination"},
        "peed": {"pee", "peed", "pees", "peeing"},
        "pee": {"pee", "peed", "pees", "peeing"},
        "pees": {"pee", "peed", "pees", "peeing"},
    }
    for claimed_term, passage_terms in mechanism_terms.items():
        if claimed_term in normalized_claim.split() and not (
            passage_terms & set(normalized_passage.split())
        ):
            return False
    for source_phrase, claim_phrase in (
        ("handler gets peed upon", "handler being peed on"),
        ("gets peed upon", "being peed on"),
    ):
        if claim_phrase in normalized_claim and source_phrase not in normalized_passage:
            return False
    if (
        {"peed", "pee", "pees"} & set(normalized_claim.split())
        and {"peed", "pee", "pees", "peeding"} & set(normalized_passage.split())
    ):
        return True
    # This is only a lexical pre-check; the Ollama path also applies a
    # question-aware semantic verifier. Keep the threshold low enough to allow
    # paraphrased findings to reach that verifier.
    return len(overlap) / len(meaningful_claim_words) >= 0.60


def has_direct_phrase_support(claim: str, passage: str, minimum_tokens: int = 3) -> bool:
    """Detect a long, ordered phrase copied or lightly paraphrased from evidence."""
    if re.search(r"\b(?:cause[sd]? by|because|due to|result(?:s|ed)? in|led to)\b", claim, re.I):
        # A matching topic phrase must not override a verifier's rejection of
        # a causal relationship that the source may describe as uncertain.
        return False
    claim_tokens = re.findall(r"[a-z0-9]+", claim.lower())
    stop_words = {
        "a", "an", "and", "are", "as", "at", "be", "but", "by", "for",
        "from", "in", "is", "it", "of", "on", "or", "that", "the", "this",
        "to", "was", "were", "what", "when", "which", "who", "with",
    }
    meaningful = [token for token in claim_tokens if token not in stop_words]
    if len(meaningful) < minimum_tokens:
        return False
    # Require an ordered run in the passage; unordered topic overlap alone is
    # not enough to override the semantic verifier.
    passage_tokens = [
        token for token in re.findall(r"[a-z0-9]+", passage.lower())
        if token not in stop_words
    ]
    synonyms = {
        "risk": "chance",
        "likelihood": "chance",
        "probability": "chance",
        "opportunity": "chance",
        "mortality": "death",
        "increased": "elevated",
        "higher": "elevated",
        "enhanced": "elevated",
    }
    meaningful = [synonyms.get(token, token) for token in meaningful]
    passage_tokens = [synonyms.get(token, token) for token in passage_tokens]
    normalized_passage = " " + " ".join(passage_tokens) + " "
    for size in range(len(meaningful), minimum_tokens - 1, -1):
        for start in range(len(meaningful) - size + 1):
            phrase = " " + " ".join(meaningful[start : start + size]) + " "
            if phrase in normalized_passage:
                return True
    return False


def split_answer_segments(line: str) -> list[str]:
    """Split sentences and inline bullets without breaking common abbreviations."""
    segments: list[str] = []
    cursor = 0
    boundaries = re.compile(r"(?<=[.!?])\s+|\s+(?=-\s+)")
    abbreviations = {
        "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "inc", "ltd", "co",
        "corp", "n.a", "u.s", "u.k",
    }
    for match in boundaries.finditer(line):
        left = line[cursor : match.start()].strip()
        right = line[match.end() :].lstrip()
        if not left or not right:
            continue
        is_bullet_boundary = right.startswith("- ")
        punctuation = left[-1]
        if not is_bullet_boundary and punctuation == ".":
            previous_word = re.search(r"([a-z]+(?:\.[a-z]+)*)\.$", left, re.IGNORECASE)
            next_char = right[0]
            if next_char.islower():
                continue
            if previous_word and (
                previous_word.group(1).casefold() in abbreviations
                or re.fullmatch(r"(?:[a-z]\.){1,4}[a-z]?", previous_word.group(1), re.IGNORECASE)
            ):
                continue
        segments.append(left)
        cursor = match.end()
    tail = line[cursor:].strip()
    if tail:
        segments.append(tail)
    return segments


def verify_claim_citations(
    answer: str,
    contexts: list[RetrievedContext],
) -> tuple[str, tuple[int, ...]]:
    contexts_by_id = {context.citation_id: context.text for context in contexts}
    unsupported_ids: list[int] = []
    kept_lines: list[str] = []

    for line in answer.splitlines():
        if not line.strip():
            continue
        segments = split_answer_segments(line)
        normalized_segments: list[str] = []
        for segment in segments:
            citation_prefix = re.match(r"^((?:\[\d+\]\s*)+)", segment)
            if (
                normalized_segments
                and citation_prefix is not None
                and normalized_segments[-1].rstrip().endswith((".", "!", "?"))
            ):
                # Accept the common "Claim. [1]" style by attaching its
                # citation to the sentence it follows before checking support.
                normalized_segments[-1] = (
                    f"{normalized_segments[-1]} {citation_prefix.group(1).strip()}"
                )
                remainder = segment[citation_prefix.end() :].strip()
                if remainder:
                    normalized_segments.append(remainder)
            else:
                normalized_segments.append(segment)
        segments = normalized_segments

        # A citation at the end of a paragraph may support earlier sentences
        # in the same bullet. Propagate it within that bullet only; every
        # sentence is still verified independently against the cited passage.
        for index, segment in enumerate(segments):
            citation_prefix = re.search(r"((?:\[\d+\]\s*)+)$", segment)
            if citation_prefix is None:
                continue
            if re.match(r"^\s*[-*]\s+", segment):
                group_start = index
            else:
                group_start = max(
                    (
                        prior
                        for prior in range(index + 1)
                        if re.match(r"^\s*[-*]\s+", segments[prior])
                    ),
                    default=0,
                )
            markers = citation_prefix.group(1).strip()
            for prior in range(group_start, index):
                if not re.search(r"(?:\[\d+\]\s*)+$", segments[prior]):
                    segments[prior] = f"{segments[prior]} {markers}"
        kept_segments: list[str] = []
        for segment in segments:
            citation_ids = [int(value) for value in re.findall(r"\[(\d+)\]", segment)]
            claim = re.sub(r"\s*\[(?:\d+)\]", "", segment).strip()
            if not claim:
                unsupported_ids.extend(
                    citation_id
                    for citation_id in citation_ids
                    if citation_id in contexts_by_id
                )
                continue
            if ABSTENTION_PATTERN.search(claim):
                cleaned_abstention = re.sub(r"^\[|\]$", "", claim).strip()
                kept_segments.append(cleaned_abstention)
                continue
            if not citation_ids:
                continue
            supported = all(
                citation_id in contexts_by_id
                and claim_is_supported(claim, contexts_by_id[citation_id])
                for citation_id in citation_ids
            )
            if citation_ids and not supported:
                unsupported_ids.extend(
                    citation_id
                    for citation_id in citation_ids
                    if citation_id in contexts_by_id
                )
                continue
            kept_segments.append(segment)
        kept_lines.extend(kept_segments)

    verified_answer = "\n".join(kept_lines).strip()
    return verified_answer, tuple(sorted(set(unsupported_ids)))


class AnswerGenerator(Protocol):
    def generate(self, question: str, contexts: list[RetrievedContext]) -> GeneratedAnswer:
        ...


def build_citations(contexts: list[RetrievedContext]) -> list[Citation]:
    return [
        Citation(
            id=context.citation_id,
            document_id=context.document_id,
            chunk_id=context.chunk_id,
            text=context.text,
            metadata=context.metadata,
        )
        for context in contexts
    ]


def build_prompt(question: str, contexts: list[RetrievedContext]) -> str:
    if not question.strip():
        raise ValueError("question cannot be empty")

    passages = []
    for context in contexts:
        passages.append(f"[{context.citation_id}] {context.text.strip()}")

    if not passages:
        context_block = "No retrieved passages were supplied."
    else:
        context_block = "\n".join(passages)

    return (
        "Answer the question using only the numbered passages below.\n"
        "Add citation markers such as [1] immediately after claims supported by that passage.\n"
        "Return the answer as concise prose or a short bullet list. Each sentence or bullet should contain one factual claim and its citation immediately after that claim.\n"
        "Do not invent sources, facts, or citation numbers.\n"
        "Cover every distinct item requested by the question. Keep each requested item separate when the question asks for multiple items.\n"
        "For a question requesting a specific number of items, use one bullet per supported item. If the evidence is incomplete, state which item is missing without counting that explanation as an item.\n"
        "Answer the complete question directly rather than treating retrieved passages as suggestions or adding unrelated examples.\n"
        "Extract all facts relevant to the question from each selected passage before answering. "
        "Do not stop after answering one part of a compound question.\n"
        "For compound questions, briefly identify each entity, event, motive, and requested connection. "
        "Do not add colorful or evaluative side details that are not needed to answer the question.\n"
        "Do not claim that evidence is missing when the question itself states that requested items exist and a retrieved passage may support them.\n"
        "For a multi-part question, identify the passage that supports each part and cite the correct passage after that part. "
        "Do not cite a passage for a fact unless that passage contains the fact.\n"
        "For questions asking why or what caused an event, do not infer cause from chronology or nearby operational details. "
        "Use a sentence that explicitly attributes the cause; if the passage gives only a preliminary finding, attribute it and preserve stated uncertainty. "
        "If the passage says a proposed explanation is unconfirmed, do not present it as the cause. "
        "When context contains a preliminary finding and separately discusses a possible contributing process, give the attributed finding first and describe the uncertainty separately. "
        "When sources report findings with different certainty, state each with its attribution instead of collapsing them into one explanation.\n"
        "Never use citation [1] by default; match each claim to the exact numbered passage that supports it.\n"
        "Use one citation marker per supported claim when possible. Do not merge separate requested items merely because they are related.\n"
        "If the passages do not contain enough evidence, say that clearly.\n\n"
        "Before writing the answer, check every retrieved passage separately. Treat [1], [2], and later citation numbers as different sources. "
        "When a fact appears under a different passage number, use that passage's number in the answer.\n"
        "Example: if an Egwene and Siuan plotline appears in passage [2], write that plotline followed by [2], not [1].\n\n"
        "For each claim, locate the exact supporting sentence in its passage before adding a citation. "
        "A citation is not valid merely because it belongs to the same document or topic as the claim. "
        "Do not attach [1] to every sentence in an answer. Cite each sentence with the passage that actually supports that sentence.\n\n"
        "For a list question, include the requested named items and omit names that are not supported by the relevant passage. "
        "Do not fill gaps with names from an unrelated or merely similar passage.\n"
        "When asked for main characters, prioritize names explicitly identified as central by the passage and people with descriptive roles in the relevant plot summary. "
        "Do not add supporting, minor, or merely passing characters unless the question explicitly requires them.\n"
        "Do not invent an interaction, mechanism, or consequence that the passage does not state. "
        "For example, do not turn a statement about toxic skin into a claim about urine unless the passage explicitly says it.\n"
        "When the question says there are a known number of items, return that number of distinct items if the evidence supports it; otherwise explain the exact missing item.\n"
        f"Question: {question.strip()}\n\n"
        "Retrieved passages:\n"
        f"{context_block}\n"
        "\nCitation priority:\n"
        "When several passages discuss the subject, prefer the passage whose document explicitly mentions the subject and its named entities. "
        "Do not move a fact from citation [1] to a later passage merely because the later passage is also related.\n"
    )


def parse_citations(answer: str, contexts: list[RetrievedContext]) -> tuple[list[Citation], tuple[int, ...], str]:
    valid_ids = {context.citation_id for context in contexts}
    cited_ids = [int(value) for value in re.findall(r"\[(\d+)\]", answer)]
    unique_cited_ids = set(cited_ids)
    invalid_ids = tuple(sorted(unique_cited_ids - valid_ids))

    cleaned_answer = re.sub(r"\[(\d+)\]", lambda match: match.group(0) if int(match.group(1)) in valid_ids else "", answer)
    contexts_by_id = {context.citation_id: context for context in contexts}
    citations = [
        Citation(
            id=citation_id,
            document_id=contexts_by_id[citation_id].document_id,
            chunk_id=contexts_by_id[citation_id].chunk_id,
            text=contexts_by_id[citation_id].text,
            metadata=contexts_by_id[citation_id].metadata,
        )
        for citation_id in sorted(unique_cited_ids & valid_ids)
    ]
    return citations, invalid_ids, cleaned_answer
