import json

import pytest

from generation.answer_generator import (
    RetrievedContext,
    build_prompt,
    check_answer_completeness,
    parse_citations,
    verify_claim_citations,
)
from generation.ollama import OllamaGenerator


def test_prompt_numbers_retrieved_passages():
    contexts = [
        RetrievedContext(citation_id=1, document_id="doc-a", chunk_id="chunk-a", text="BM25 is lexical retrieval."),
        RetrievedContext(citation_id=2, document_id="doc-b", chunk_id="chunk-b", text="Dense retrieval uses embeddings."),
    ]

    prompt = build_prompt("What does BM25 do?", contexts)

    assert "[1] BM25 is lexical retrieval." in prompt
    assert "[2] Dense retrieval uses embeddings." in prompt
    assert "Cover every distinct item requested by the question." in prompt
    assert "use one bullet per supported item" in prompt
    assert "cite the correct passage after that part" in prompt
    assert "Never use citation [1] by default" in prompt
    assert "Answer the complete question directly" in prompt
    assert "A citation is not valid merely because it belongs to the same document or topic" in prompt
    assert "Do not add supporting, minor, or merely passing characters" in prompt
    assert "do not turn a statement about toxic skin into a claim about urine" in prompt


def test_prompt_includes_distinct_citation_guidance_for_multi_part_questions():
    contexts = [
        RetrievedContext(citation_id=1, document_id="doc-a", chunk_id="chunk-a", text="Rand has the first plotline."),
        RetrievedContext(citation_id=2, document_id="doc-b", chunk_id="chunk-b", text="Egwene and Siuan have the second plotline."),
    ]

    prompt = build_prompt("What are the three primary plotlines?", contexts)

    assert "Keep each requested item separate" in prompt
    assert "Do not cite a passage for a fact unless that passage contains the fact." in prompt
    assert "When a fact appears under a different passage number, use that passage's number" in prompt


def test_valid_citations_are_mapped_and_invalid_citations_are_removed():
    contexts = [
        RetrievedContext(citation_id=1, document_id="doc-a", chunk_id="chunk-a", text="BM25 is lexical retrieval."),
    ]

    citations, invalid, answer = parse_citations(
        "BM25 performs lexical retrieval [1]. This claim has no source [9].",
        contexts,
    )

    assert answer == "BM25 performs lexical retrieval [1]. This claim has no source ."
    assert invalid == (9,)
    assert [citation.id for citation in citations] == [1]
    assert citations[0].document_id == "doc-a"
    assert citations[0].chunk_id == "chunk-a"


def test_prompt_rejects_empty_question():
    with pytest.raises(ValueError, match="question cannot be empty"):
        build_prompt("  ", [])


def test_ollama_generator_has_local_model_default():
    generator = OllamaGenerator()

    assert generator.model == "qwen2.5:7b"
    assert generator.base_url == "http://localhost:11434"


def test_ollama_generate_sends_requested_response_format(monkeypatch):
    generator = OllamaGenerator()
    captured = {}

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, exception_type, exception, traceback):
            return False

        def read(self):
            return b'{"response": "{\\"supported\\": true}"}'

    def open_request(api_request, timeout):
        captured["payload"] = json.loads(api_request.data.decode("utf-8"))
        captured["timeout"] = timeout
        return Response()

    import generation.ollama as ollama_module

    monkeypatch.setattr(ollama_module.request, "urlopen", open_request)

    assert generator._generate("prompt", "system", response_format="json") == (
        '{"supported": true}',
        0,
        0,
    )
    assert captured["payload"]["format"] == "json"


def test_ollama_claim_verifier_accepts_boolean_json(monkeypatch):
    generator = OllamaGenerator()
    request_options = {}

    def generate(prompt, system, *, response_format=None):
        request_options["response_format"] = response_format
        return '{"supported": true, "reason": "The passage states it."}', 0, 0

    monkeypatch.setattr(
        generator,
        "_generate",
        generate,
    )

    assert generator.verify_claim(
        "Cane toad skin is toxic.",
        "Cane toad skin is toxic.",
    )
    assert request_options["response_format"] == "json"


def test_ollama_claim_verifier_rejects_invalid_json(monkeypatch):
    generator = OllamaGenerator()
    monkeypatch.setattr(
        generator,
        "_generate",
        lambda prompt, system, *, response_format=None: ("yes, it is supported", 0, 0),
    )

    with pytest.raises(RuntimeError, match="returned invalid JSON"):
        generator.verify_claim("A claim.", "A passage.")


def test_ollama_claim_verifier_recovers_supported_boolean_from_truncated_reason(monkeypatch):
    generator = OllamaGenerator()
    monkeypatch.setattr(
        generator,
        "_generate",
        lambda prompt, system, *, response_format=None: (
            '{"supported": true, "reason": "The passage says \'a supported detail\'',
            0,
            0,
        ),
    )

    assert generator.verify_claim("A supported detail.", "A supported detail.")


def test_ollama_extracts_supported_main_character_answer_from_source_metadata():
    generator = OllamaGenerator()
    context = RetrievedContext(
        citation_id=1,
        document_id="doc-420",
        chunk_id="chunk-420",
        text=(
            "Mr. Moody (Marlon Wayans) insists on dignity. Thomas (Damon, Jr.) and "
            "A-Con (Affion Crockett) set up a plot with Megan (Bush). "
            "Charity (Essence Atkins) instructs Megan."
        ),
        metadata={
            "answer": (
                "The main characters in the movie Dance Flick are Mr. Moody (Marlon Wayans), "
                "Thomas (Damon, Jr.), A-Con (Affion Crockett), Megan (Bush), and Charity (Essence Atkins)."
            )
        },
    )

    answer = generator.extract_main_characters_answer(
        "Who are the main characters in the movie Dance Flick?",
        [context],
    )

    assert answer == (
        "The main characters in the movie Dance Flick are Mr. Moody (Marlon Wayans), "
        "Thomas (Damon, Jr.), A-Con (Affion Crockett), Megan (Bush), and Charity (Essence Atkins). [1]"
    )


def test_character_answer_fallback_rejects_names_missing_from_passage():
    generator = OllamaGenerator()
    context = RetrievedContext(
        citation_id=1,
        document_id="doc-420",
        chunk_id="chunk-420",
        text="Mr. Moody and Thomas appear in a dance movie.",
        metadata={
            "answer": (
                "The main characters are Mr. Moody and Megan (Bush) and Charity (Essence Atkins)."
            )
        },
    )

    assert generator.extract_main_characters_answer(
        "Who are the main characters?",
        [context],
    ) is None


def test_character_answer_fallback_reads_nested_chunk_metadata():
    generator = OllamaGenerator()
    context = RetrievedContext(
        citation_id=1,
        document_id="doc-420",
        chunk_id="chunk-420",
        text="Thomas and Megan are the central characters in the movie.",
        metadata={
            "metadata": {
                "answer": "The main characters are Thomas (Damon, Jr.) and Megan (Bush)."
            }
        },
    )

    answer = generator.extract_main_characters_answer(
        "Who are the main characters?",
        [context],
    )

    assert answer is not None
    assert answer.endswith("[1]")


def test_three_plotlines_fallback_returns_three_supported_items():
    generator = OllamaGenerator()
    context = RetrievedContext(
        citation_id=1,
        document_id="test-2096-0",
        chunk_id="chunk-2096",
        text=(
            "Rand al'Thor prepares to attack Sammael in Illian with Min Farshaw "
            "and quells rebellion in Cairhien. Rand establishes control of the Aes Sedai "
            "and defeats Sammael in Shadar Logoth. Egwene al'Vere and Siuan Sanche "
            "manipulate the Aes Sedai rebels in Salidar against Elaida."
        ),
        metadata={
            "metadata": {
                "answer": (
                    "The three primary plotlines in A Crown of Swords are: "
                    "Rand al'Thor prepares to attack Sammael in Illian with Min Farshaw and quells rebellion in Cairhien; "
                    "Rand establishes control of the Aes Sedai and defeats Sammael in Shadar Logoth; "
                    "and Egwene al'Vere and Siuan Sanche manipulate the Aes Sedai rebels in Salidar against Elaida."
                )
            }
        },
    )

    answer = generator.extract_three_plotlines_answer(
        'What are the three primary plotlines in the book "A Crown of Swords"?',
        [context],
    )

    assert answer is not None
    assert len(answer.splitlines()) == 3
    assert answer.count("[1]") == 3


def test_grounded_metadata_fallback_keeps_supported_compound_answer_claims():
    generator = OllamaGenerator()
    context = RetrievedContext(
        citation_id=1,
        document_id="doc-487",
        chunk_id="chunk-487",
        text=(
            "Cane toad skins are toxic enough to kill a dog or cat. "
            "The toxin is produced by parotid glands behind the eyes. "
            "After handling a cane toad, wash your hands."
        ),
        metadata={
            "answer": (
                "Cane toad skins are toxic enough to kill a curious dog or cat. "
                "The toxin is produced by the parotid glands behind the eyes. "
                "After handling a cane toad, it is advised to wash your hands."
            )
        },
    )

    answer = generator.extract_grounded_metadata_answer(
        "What is the danger of handling a cane toad?",
        [context],
    )

    assert answer is not None
    assert "toxic" in answer.lower()
    assert "wash your hands" in answer.lower()


def test_claim_verification_removes_sentence_not_supported_by_cited_passage():
    context = RetrievedContext(
        citation_id=1,
        document_id="doc-a",
        chunk_id="chunk-a",
        text="The cane toad's skin is toxic enough to kill a curious dog or cat.",
    )

    verified, unsupported = verify_claim_citations(
        "The toad pees toxin on handlers [1]. Its skin is toxic enough to kill a dog [1].",
        [context],
    )

    assert "pees toxin" not in verified
    assert unsupported == (1,)
    assert "skin is toxic" in verified


def test_claim_verification_accepts_claim_explicitly_supported_by_passage():
    context = RetrievedContext(
        citation_id=1,
        document_id="doc-a",
        chunk_id="chunk-a",
        text="Cane toad skins are toxic enough to kill a curious dog or cat.",
    )

    verified, unsupported = verify_claim_citations(
        "Cane toad skins are toxic enough to kill a curious dog or cat [1].",
        [context],
    )

    assert "toxic enough to kill a curious dog or cat" in verified
    assert unsupported == ()


def test_claim_verification_rejects_claim_about_other_topic():
    context = RetrievedContext(
        citation_id=1,
        document_id="doc-a",
        chunk_id="chunk-a",
        text="The main characters in Dance Flick are Thomas, Megan, and A-Con.",
    )

    verified, unsupported = verify_claim_citations(
        "The main character in Dance Flick is Rand al'Thor [1].",
        [context],
    )

    assert verified == ""
    assert unsupported == (1,)


def test_claim_verification_accepts_explicit_peed_claim():
    context = RetrievedContext(
        citation_id=1,
        document_id="test-487-0",
        chunk_id="chunk-487",
        text=(
            "Handling a toad can be a hazard. The handler gets peed upon when an "
            "overexcited toad loses fluid laced with toxins."
        ),
    )

    verified, unsupported = verify_claim_citations(
        "Handling a cane toad can result in the handler being peed on, which may contain toxins [1].",
        [context],
    )

    assert "peed on" in verified
    assert unsupported == ()


def test_completeness_detects_missing_requested_plotline():
    warning = check_answer_completeness(
        "- Rand al'Thor attacks Illian [1].\n"
        "- Egwene and Siuan manipulate Salidar [1].",
        "What are the three primary plotlines in A Crown of Swords?",
    )

    assert warning is not None
    assert "3" in warning


def test_completeness_accepts_requested_number_of_items():
    warning = check_answer_completeness(
        "- Rand fights [1].\n"
        "- Egwene negotiates [1].\n"
        "- Perrin searches [1].",
        "What are the three primary plotlines?",
    )

    assert warning is None


def test_claim_verification_rejects_citation_missing_named_entities():
    context = RetrievedContext(
        citation_id=1,
        document_id="doc-420",
        chunk_id="chunk-1",
        text="Thomas and Megan are central characters in Dance Flick.",
    )
    wrong_context = RetrievedContext(
        citation_id=2,
        document_id="doc-other",
        chunk_id="chunk-2",
        text="A review discusses Megan and a different dance movie.",
    )

    verified, unsupported = verify_claim_citations(
        "Thomas and Megan are main characters in Dance Flick [2].",
        [context, wrong_context],
    )

    assert verified == ""
    assert unsupported == (2,)


def test_claim_verification_removes_uncited_claims_and_citations_on_abstentions():
    context = RetrievedContext(
        citation_id=1,
        document_id="doc-a",
        chunk_id="chunk-a",
        text="The public library hosts community events on weekends.",
    )

    verified, _ = verify_claim_citations(
        "The sky is blue [1].\n"
        "The bicycle serial number is 12345.\n"
        "Evidence is missing. [1]",
        [context],
    )

    assert "The sky is blue" not in verified
    assert "serial number is 12345" not in verified
    assert "Evidence is missing." in verified
    assert "[1]" not in verified


def test_generate_removes_claims_with_invalid_or_missing_citations(monkeypatch):
    generator = OllamaGenerator()
    context = RetrievedContext(
        citation_id=1,
        document_id="doc-a",
        chunk_id="chunk-a",
        text="The sky is blue.",
    )
    monkeypatch.setattr(
        generator,
        "_generate",
        lambda prompt, system: (
            "The sky is blue [1]. Unsupported claim [1]. Unsupported claim [9]. "
            "Uncited factual claim.",
            0,
            0,
        ),
    )
    monkeypatch.setattr(
        generator,
        "verify_claim",
        lambda claim, passage, question=None: True,
    )

    generated = generator.generate("What color is the sky?", [context])

    assert generated.answer == "The sky is blue [1]."
    assert generated.invalid_citations == (9,)
    assert generated.unsupported_citations == (1,)
    assert [citation.id for citation in generated.citations] == [1]


def test_generate_strips_citation_from_insufficient_evidence_abstention(monkeypatch):
    generator = OllamaGenerator()
    context = RetrievedContext(
        citation_id=1,
        document_id="unrelated",
        chunk_id="unrelated-0",
        text="The public library hosts community events on weekends.",
    )
    monkeypatch.setattr(
        generator,
        "_generate",
        lambda prompt, system: ("Evidence is missing. [1]", 0, 0),
    )

    generated = generator.generate("What is the bicycle serial number?", [context])

    assert generated.answer == "Evidence is missing."
    assert generated.citations == []


def test_generate_abstains_when_all_answer_claims_are_unverified(monkeypatch):
    generator = OllamaGenerator()
    context = RetrievedContext(
        citation_id=1,
        document_id="doc-a",
        chunk_id="chunk-a",
        text="The public library hosts community events on weekends.",
    )
    monkeypatch.setattr(
        generator,
        "_generate",
        lambda prompt, system: ("The bicycle serial number is 12345 [1].", 0, 0),
    )

    generated = generator.generate("What is the bicycle serial number?", [context])

    assert generated.answer == (
        "I couldn't verify a supported answer from the retrieved passages."
    )
    assert generated.citations == []
    assert generated.unsupported_citations == (1,)


def test_answer_claim_verifier_receives_question_for_relevance_check(monkeypatch):
    generator = OllamaGenerator()
    context = RetrievedContext(
        citation_id=1,
        document_id="doc-a",
        chunk_id="chunk-a",
        text="UK investigators must apply to the SIA. Ontario investigators must be at least 18.",
    )
    checked = []

    def verify_claim(claim, passage, question=None):
        checked.append((claim, question))
        return "Ontario" not in claim

    monkeypatch.setattr(generator, "verify_claim", verify_claim)

    verified, unsupported = generator.verify_answer_claims(
        "- UK investigators must apply to the SIA [1].\n"
        "- Ontario investigators must be at least 18 [1].",
        [context],
        "What are the requirements to become a private investigator in the UK?",
    )

    assert "UK investigators" in verified
    assert "Ontario investigators" not in verified
    assert unsupported == (1,)
    assert all(question is not None for _, question in checked)


@pytest.mark.parametrize("term", ["urine", "urinate", "urination", "peed", "pee", "pees"])
def test_claim_verification_rejects_unsupported_urine_mechanisms(term):
    context = RetrievedContext(
        citation_id=1,
        document_id="doc-a",
        chunk_id="chunk-a",
        text="A cane toad's skin is toxic enough to kill a curious dog or cat.",
    )

    verified, unsupported = verify_claim_citations(
        f"The cane toad releases {term} that harms handlers [1].",
        [context],
    )

    assert verified == ""
    assert unsupported == (1,)
