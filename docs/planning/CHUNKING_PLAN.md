# Chunking Plan

## Status

- Phase: baseline implementation complete; variant comparison deferred
- Approach: use a simple configurable chunker with the 800/100-character baseline
- Baseline decision: keep 800/100 for the hybrid MVP because 97.25% Recall@10 does not provide sufficient evidence for immediate chunk changes
- Deferred decision: compare full-document, 500/75, and 1,000/150 variants after answer generation or failure evidence shows a chunk-quality bottleneck

## Dataset

The normalized documents are stored as JSONL files in:

```text
data/documents/huggingface/neural-bridge__rag-dataset-12000/
```

The relevant first input is:

```text
data/documents/huggingface/neural-bridge__rag-dataset-12000/train-documents.jsonl
```

Each source context is one document record with:

- `id`
- `source_dataset`
- `source_split`
- `source_row`
- `text`
- `metadata`

The evaluation ground truth is in:

```text
data/eval/neural-bridge__rag-dataset-12000-train-eval.jsonl
data/eval/neural-bridge__rag-dataset-12000-test-eval.jsonl
```

## Objective

Create deterministic chunks that preserve enough context to answer questions while not making chunks unnecessarily large or expensive to retrieve.

## Baseline implementation

Start with one character-based chunker using paragraph-aware boundaries:

1. Normalize CRLF/CR line endings to LF.
2. Trim whitespace at document boundaries; preserve meaningful internal whitespace and paragraph boundaries.
3. Split on paragraph boundaries when possible.
4. Pack paragraphs into chunks up to the configured maximum size.
5. If a paragraph is too large, fall back to sentence boundaries.
6. If a sentence is too large, split at word boundaries without breaking words.
7. Trim whitespace from each chunk edge without changing meaningful internal whitespace.
8. Apply a configurable overlap between adjacent chunks.
9. Write chunks deterministically to JSONL.

Recommended starting configuration:

- Chunk size: 800 characters
- Overlap: 100 characters
- Unit: characters in the baseline implementation

Do not yet add semantic chunking, embedding-aware splitting, tables, summaries, or document-specific parsers. Those are later options only if the baseline evaluation is insufficient.

## Chunk record format

Each generated record should contain:

```json
{
  "id": "<document-id>:chunk:<chunk-index>",
  "document_id": "<source document id>",
  "chunk_index": 0,
  "text": "chunk text",
  "start_char": 0,
  "end_char": 800,
  "source_dataset": "neural-bridge/rag-dataset-12000",
  "source_split": "train",
  "source_row": 0,
  "metadata": {}
}
```

Overlap should be represented clearly in `start_char`/`end_char`. The source `text`, original document ID, and source row must remain available for debugging and relevance evaluation.

## Initial code and tests

### Implementation

Add:

```text
src/chunking/chunker.py
src/chunking/prepare_chunks.py
```

A CLI should accept at minimum:

```bash
py -3.12 -m chunking.prepare_chunks \
  --input data/documents/huggingface/neural-bridge__rag-dataset-12000/train-documents.jsonl \
  --output data/chunks/neural-bridge__rag-dataset-12000/train-chunks.jsonl \
  --chunk-size 800 \
  --overlap 100
```

### Unit tests

Add tests under `tests/unit/chunking/` for:

- Empty input
- Short documents that remain a single chunk
- Paragraph boundaries
- Long paragraphs with sentence fallback
- Long sentences with word-boundary fallback
- Requested overlap
- Stable chunk IDs
- No chunk contains only whitespace
- Metadata remains attached to every chunk
- Output is deterministic between runs

### Integration check

For a generated chunk file, verify:

- Every chunk has a non-empty ID, document ID, text, and chunk index
- Chunk indexes are sequential for each document
- Chunk text falls within the source document character range
- The overlap between adjacent chunks is consistent with the configured value
- The number and distribution of chunks are reasonable

## Evaluation experiment

Before adding advanced chunking, evaluate the baseline using the existing relevant document IDs. Run retrieval separately because chunk-level relevance is already known from the source document.

Compare the baseline configuration against:

| Variant | Chunk size | Overlap |
| --- | ---: | ---: |
| Control | Full document | 0 |
| Small | 500 characters | 75 |
| Baseline | 800 characters | 100 |
| Large | 1,000 characters | 150 |

Use a representative sample first, such as 500–1,000 evaluation questions, before processing all available test questions.

Record for each run:

- Chunk configuration
- Split name
- Number of documents and chunks
- Recall@5
- Recall@10
- Precision@K
- MRR
- Mean chunks per document
- Empty or truncated chunk count

## Success criteria

Treat the baseline as acceptable only if it preserves source context and produces retrieval quality that is at least as good as the full-document control without an unacceptable chunk count.

Suggested initial targets:

- Recall@5: no lower than the documented full-document baseline
- Recall@10: measurable improvement over Recall@5
- Zero empty chunks
- No duplicated source text outside the configured overlap
- Deterministic output for the same input and configuration

These targets can be revised after measuring real results. The first decision should be based on observed retrieval metrics, not on assumptions.

## Modification triggers

Change chunk size or overlap only when the experiment indicates a problem, such as:

- Many relevant answers fall near chunk boundaries.
- Small chunks lose required context.
- Large chunks reduce retrieval precision.
- Character count does not correspond well to model token limits.
- A document format performs materially worse than the dataset average.

If baseline results are not sufficient, try in this order:

1. Tune size and overlap.
2. Improve sentence-aware boundary selection.
3. Add token-based chunking or token limits.
4. Add overlap based on actual tokens.
5. Add document-format-aware and semantic strategies.

## Milestone status

The baseline chunking milestone is complete when:

- The baseline chunker and CLI work end-to-end on one split. Complete.
- Unit and integration checks pass. Complete for the available suite.
- Baseline chunks are generated for the train and test splits. Complete.
- The four configurations are compared using retrieval metrics. Deferred until there is a demonstrated chunk-related bottleneck.
- The selected baseline configuration and measured result are recorded in the project plan. Complete for the 800/100 baseline with hybrid retrieval.

At present, chunk variants remain planned validation work rather than an immediate MVP requirement. Run them later with hybrid retrieval held fixed unless answer-generation evaluation or targeted boundary analysis produces a specific chunk-size hypothesis.
