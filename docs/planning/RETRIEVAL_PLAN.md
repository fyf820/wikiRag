# Retrieval Baseline Plan

## Status

- Phase: retrieval MVP complete
- Approach: full dense, BM25, and hybrid comparison using the same index and test split
- Scope: hybrid RRF is selected for answer generation; weighted fusion, reranking, and chunk variants are deferred
- Decision rule: keep isolated experiments and retain the simpler configuration when it provides sufficient quality

## Completed baseline results

The full test split contains 2,399 questions. The 800/100 chunk baseline was evaluated with one embedding model and the same document-level metrics for every method:

| Method | Recall@5 | Recall@10 | MRR | nDCG@10 | Failures |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense | 92.21% | 93.58% | 0.892574 | 0.903161 | 154 |
| BM25 | 95.12% | 96.17% | 0.928563 | 0.936671 | 92 |
| Hybrid RRF | 96.00% | 97.25% | 0.934974 | 0.944079 | 66 |

The final hybrid configuration uses 50 dense candidates and 50 BM25 candidates, Reciprocal Rank Fusion with constant 60, and final document-level top 10 results. Failure analysis classified all 66 hybrid misses. Twenty-two have relevant chunks in the hybrid top 50; forty-four do not.

## Goal

Build a small, deterministic retrieval baseline that can answer:

- Does vector search retrieve the source document that contains the expected answer?
- Does changing chunk size or overlap improve document recall?
- How much retrieval quality is lost by returning the wrong chunks or ranking relevant chunks too low?

## Dataset inputs

Documents and chunks are stored locally:

```text
data/documents/huggingface/neural-bridge__rag-dataset-12000/{train,test}-documents.jsonl
data/chunks/neural-bridge__rag-dataset-12000/{train,test}-chunks.jsonl
data/eval/neural-bridge__rag-dataset-12000-{train,test}-eval.jsonl
```

The evaluation cases contain questions, expected answers, and relevant source document IDs.

## Baseline configuration

Begin with:

- Embedding model: one provider/model selected for the baseline
- Chunk size: 800 characters
- Chunk overlap: 100 characters
- Distance: cosine similarity
- Reranking: disabled
- Metadata filtering: disabled
- Search type: dense vector search only
- Candidate count: K = 5 and K = 10
- Cross-run seed/configuration: fixed and recorded

If a different embedding provider or model is selected later, run the retrieval baseline again rather than comparing scores with the original configuration implicitly.

## Architecture guideline

Use small interfaces so retrieval components can be replaced without rewriting evaluation.

```text
Embedder
  embed_texts(texts) -> vectors

VectorStore
  add(chunks, vectors)
  search(query_vector, top_k) -> SearchResult[]
  delete_document(document_id)

Retriever
  retrieve(question, top_k) -> RetrievedChunk[]
```

Expected `SearchResult` information:

- Chunk ID
- Document ID
- Similarity score
- Chunk text
- Source split
- Source row
- Chunk index

Suggested modules:

```text
src/embeddings/embedder.py
src/embeddings/local_embedder.py
src/retrieval/vector_store.py
src/retrieval/retriever.py
src/evaluation/retrieval_metrics.py
```

For the first implementation, providers may be implemented in configuration but the core search and evaluation code must remain provider-independent.

## Indexing flow

1. Read chunk JSONL records.
2. Validate required fields and remove empty chunk text.
3. Batch chunks for embedding.
4. Generate one vector for each chunk.
5. Store vectors and chunk/document metadata together.
6. Use a deterministic collection or index name containing the embedding model and chunk configuration.
7. Build the index independently for train and test chunks.
8. Preserve source document IDs so evaluation can convert chunk matches back to relevant documents.

For this MVP, rebuilding the full local index is acceptable. Do not implement incremental updates or distributed indexing yet.

## Search flow

1. Embed the question with the same model used for chunks.
2. Retrieve the top K chunks.
3. Remove duplicate chunks, if any.
4. Map each chunk back to its source document ID.
5. Compute metrics at both chunk and document level.
6. Record retrieved IDs, scores, and source document IDs for failed queries.

Document-level Recall@K should use the source document IDs marked relevant in the evaluation file. Chunk-level recall is useful for debugging only and must be recorded separately.

## Basic implementation CLI

The baseline can initially be run with commands such as:

```bash
py -3.12 -m embeddings.build_index \
  --chunks data/chunks/neural-bridge__rag-dataset-12000/test-chunks.jsonl \
  --collection rag-test-baseline

py -3.12 -m evaluation.evaluate_retrieval \
  --questions data/eval/neural-bridge__rag-dataset-12000-test-eval.jsonl \
  --index rag-test-baseline \
  --top-k 10
```

Exact CLI names may change, but all indexing and evaluation runs should expose the embedding model, chunk configuration, dataset split, and top K.

## Metrics

Implement these retrieval metrics first:

- Recall@5 at document level
- Recall@10 at document level
- Mean Reciprocal Rank (MRR)
- Precision@5 at document level
- Precision@10 at document level
- nDCG@10 when relevance grades are available

A relevant chunk should map to its source document ID. For this dataset, document-level metrics are the primary measure of success because evaluation relevance is expressed at the document level.

Store each run's metrics in a JSON summary and failed questions in a separate error analysis file.

## Evaluation procedure

1. Validate that relevant document IDs exist in the indexed document set.
2. Begin with a representative 500-question sample.
3. Run the 800/100-character baseline on the same sample.
4. Compare the full-document control and the chunk-size variants on the same sample and embedding model.
5. Check whether failures cluster around long documents, boundaries, entity-heavy questions, or specific source topics.
6. Run the complete test split only after the code and metrics are verified on the sample.
7. Record all configuration and results in the project log.

Planned chunk experiments:

| Variant | Chunk size | Overlap |
| --- | ---: | ---: |
| Full-document control | Full document | 0 |
| Small | 500 characters | 75 |
| Baseline | 800 characters | 100 |
| Large | 1,000 characters | 150 |

Do not mix chunking experiments with embedding-model changes unless the goal is a full-factor comparison.

## Initial tests

Unit tests should cover:

- Empty chunk lists
- Missing required chunk fields
- Duplicate chunk IDs
- Stable embedding batches
- Cosine similarity ordering
- Top-K limits
- Mapping a chunk result to its document ID
- Document deduplication in retrieved results
- Recall@K calculations
- MRR calculations

Integration tests should:

- Index a tiny fixture corpus.
- Retrieve a known relevant chunk by direct question similarity.
- Verify expected source document ID mapping.
- Produce a valid metrics summary for the fixture.
- Rebuild the same index and verify deterministic chunk/document IDs.

## Failure analysis

For poor queries, inspect:

- Top retrieved chunk IDs and source document IDs
- Overlap chunks around the relevant boundary
- Relevant source document chunk coverage
- Question and answer wording
- Whether the relevant passage is too long, too short, or split across boundaries
- Candidate rank of the source document
- Duplicate results from multiple chunks of the same document

## Success criteria

The baseline retrieval phase is complete when:

- Chunk records embed and index successfully.
- Questions retrieve ranked chunk candidates.
- Chunk candidates map to source document IDs.
- Recall@5, Recall@10, precision, MRR, and nDCG are reported consistently.
- A reproducible 500-question sample has been run.
- Failed questions are available for chunking and retrieval analysis.
- The full test split can be run with the same configuration.

There is no requirement to optimize every metric immediately. The first goal is a trusted, repeatable baseline.

## Selected and deferred improvements

Selected for the MVP:

1. Dense retrieval using cosine similarity
2. BM25 lexical retrieval
3. Reciprocal rank fusion with constant 60

Deferred until answer generation or measured retrieval evidence identifies a need:

1. Weighted dense/BM25 score fusion
2. Metadata filters
3. Query rewriting
4. Cross-encoder reranking
5. Small/large chunk strategies such as parent-child retrieval
6. Full-document and alternate chunk-size comparisons
7. Exact and near-duplicate removal
8. Incremental indexing
9. Vector database deployment

Chunk and reranking experiments should be driven by the remaining hybrid failure evidence rather than tried only to optimize individual cases. Answer generation, citations, grounding, and end-to-end RAG evaluation are the next milestones.
