# Answer Generation with Citations Plan

## Status

- Phase: answer generation MVP — complete
- Approach: local Ollama implementation validated with the five-case manual benchmark
- Next provider work: Google AI Studio/Gemini remains optional after generic claim extraction is stable
- Scope: use the selected hybrid RRF retriever and return grounded answers with validated citations
- Decision rule: keep core retrieval, prompt construction, citation handling, and generation provider-independent

## Objective

Generate answers from retrieved passages while preserving source document and chunk metadata. Every cited passage must exist in the retrieved context, and unsupported or insufficient evidence must be handled explicitly.

## Implemented MVP

- Provider-neutral `AnswerGenerator` protocol.
- Ollama generation with `qwen2.5:7b` as the default local model.
- Prompt-local citation IDs mapped to document and chunk metadata.
- Citation parsing, invalid-citation removal, and source mapping.
- Grounded prompting for source-only, multi-part, and claim-specific answers.
- Lexical claim-support checking plus an Ollama second-pass claim verifier.
- Document expansion limited to the selected top document.
- Merged chunks grouped by document into bounded source contexts.
- Completeness warnings for requested numeric item counts.
- Named-entity citation guards and limited pee/urine mechanism checks.
- Manual regression coverage for `test-487`, `test-1308`, `test-2058`, `test-2096`, and `test-420`.

## Current limitations and follow-up work

- Relevant evidence can occur outside the top-ranked document.
- Document expansion should select relevant documents based on evidence, not always assume rank 1 is correct.
- Character-list, three-plotline, and compound-answer metadata fallbacks are temporary dataset-specific aids.
- Lexical verification is overlap-based and should not be treated as semantic entailment.
- Semantic verification depends on Ollama JSON and can remove valid claims when the model fails or is conservative.
- Answer quality must be tested on a larger representative sample, not only the five manual cases.
- Generic claim extraction and source-grounded sentence selection should replace metadata-answer fallbacks.

## Deliverables

### 1. Provider-neutral answer generator interface

Define the generation contract separately from Ollama and Gemini implementations.

```python
class AnswerGenerator(Protocol):
    def generate(
        self,
        question: str,
        contexts: list[RetrievedChunk],
    ) -> GeneratedAnswer:
        ...
```

Generation configuration should include:

- Provider
- Model
- Temperature
- Maximum output length
- Maximum retrieved context

### 2. Citation-aware retrieved context

Assign each retrieved chunk a unique citation ID in ranked order and preserve:

- Citation ID
- Document ID
- Chunk ID
- Source text
- Filename or URL, when available
- Optional page or section metadata
- Retrieval rank and score

A bounded context should be formatted before prompting. Citation IDs should not depend on provider output and must remain stable throughout validation.

### 3. Grounded-answer prompt

Include in the prompt:

- The user's question
- Numbered retrieved passages
- A requirement to use only supplied passages
- A requirement to add markers such as `[1]` after supported claims
- A requirement not to invent sources or citations
- Instructions to state when the passages do not contain enough evidence

Example structure:

```text
Answer the question using only the numbered passages below.
Use citation markers such as [1] after supported statements.
Do not invent citations. If the passages are insufficient, say so.

Question: <question>

[1] <passage 1>
[2] <passage 2>
```

Keep system instructions, prompt assembly, and provider calls separate to permit focused tests and prompt changes.

### 4. Ollama implementation first

Implement the local provider before adding hosted models:

- Verify Ollama is installed and reachable.
- Select and document a practical local model. The initial implementation defaults to the general-purpose `qwen2.5:7b`, which is installed in the development environment. A smaller model such as `qwen2.5:3b` can be used for lower-memory hardware.
- Add provider/model configuration through environment variables.
- Handle unavailable service or missing model errors clearly.
- Keep Ollama-specific dependencies outside the core RAG orchestration.

Example local configuration:

```text
LLM_PROVIDER=ollama
LLM_MODEL=qwen2.5:7b
```

Ollama should be the reproducible default because local development and automated tests should not consume API tokens.

### 5. Optional Google AI Studio integration

After Ollama end-to-end generation works, implement Gemini behind the same interface:

- Load `GOOGLE_API_KEY` from environment variables.
- Keep credentials out of source control and example data.
- Read the provider and model from configuration.
- Make live Gemini calls opt-in.
- Skip live hosted-provider tests when credentials are unavailable.

```text
LLM_PROVIDER=gemini
LLM_MODEL=<currently supported Gemini model>
```

The final application should support switching providers without changing retrieval or answer-generation orchestration.

## Citation output

Normalize provider responses into application-level output rather than exposing raw provider text alone.

```python
{
    "answer": "BM25 is used for lexical retrieval [1].",
    "citations": [
        {
            "id": 1,
            "document_id": "docs/architecture.md",
            "chunk_id": "chunk-8",
            "text": "BM25 performs lexical retrieval.",
        }
    ],
}
```

Citation validation should:

- Parse supported citation markers.
- Reject markers that do not map to retrieved passages.
- Detect malformed or duplicated citations.
- Confirm source metadata exists for every returned citation.
- Flag provider output that is empty, incomplete, or unsupported.

This validation cannot prove semantic support for every claim, so answer-level support must later be checked during evaluation.

## Provider and fallback behavior

- Ollama is the default development provider.
- Gemini can be selected for a hosted demonstration.
- Provider/model compatibility should be reported before a generation call when practical.
- Provider failures should produce clear application errors.
- Do not silently return an answer containing invented citations.
- Any fallback from Gemini to Ollama should be explicit and should verify Ollama availability first.

## Implementation sequence

1. Add retrieved-chunk and generated-answer data structures.
2. Add the provider-neutral answer generator interface.
3. Implement prompt assembly and citation formatting.
4. Implement Ollama and verify one end-to-end question.
5. Implement citation parsing, validation, and source mapping.
6. Add unit tests with mocked generator clients.
7. Add Gemini as an optional provider after local behavior is stable.
8. Add one small manual provider comparison.
9. Add a CLI or demo showing the answer, citations, and source text.

## Tests

### Unit tests

Mock all provider calls and test:

- Prompt assembly
- Citation numbering
- Provider selection and configuration
- Valid citation parsing
- Citations outside the retrieved range
- Malformed and duplicated citations
- Empty provider output
- Insufficient-context responses
- Ollama request and response handling with a fake client
- Conversion from retrieved chunks to final source metadata

### Integration tests

Use a tiny fixture corpus and mock provider responses to verify:

- Hybrid retrieval can feed generation.
- A generated answer maps citations to source chunks.
- Provider switching does not change core orchestration.
- The CLI/demo returns a valid answer-and-citation structure.

### Live API tests

- Keep live Gemini tests opt-in.
- Skip them when credentials are absent.
- Run only a limited number of representative questions to protect free-tier quota.
- Record provider, model, prompt, response, token usage, and latency for manual comparisons when possible.

## Evaluation

Begin with a small sample before running answer generation over the full test split.

Measure:

- Answer correctness
- Groundedness: whether claims are supported by supplied passages
- Faithfulness: whether the response reflects those passages without unsupported additions
- Citation precision: whether cited passages support cited claims
- Citation recall: whether supported claims receive citations
- Insufficient-evidence behavior
- Provider/model latency
- Hosted-provider token usage and cost

Use both retrieved-context evaluation and final-answer evaluation. Retrieval Recall@10 alone cannot determine whether generation succeeds because relevant evidence may still be missing, truncated, or incorrectly interpreted.

## Demo output

One end-to-end example should display:

- Question
- Generated answer
- Citation markers in the answer
- Source document and chunk IDs
- Supporting source text
- Selected provider and model

## Acceptance criteria

The phase is complete when:

- Ollama provides a reproducible local answer-generation path without API credentials.
- Core generation code has no provider SDK calls embedded directly in retrieval or orchestration code.
- Every returned citation maps to an existing retrieved chunk.
- Malformed citations are removed or flagged.
- Insufficient retrieved evidence produces a clear response instead of an unsupported answer.
- The standard test suite does not spend hosted API tokens.
- Gemini remains optional and can be enabled through configuration after Ollama works without changing the generation interface.
- Prompt changes, provider changes, and citation validation are covered by tests or fixtures.
