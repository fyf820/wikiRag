from generation.local_rag import expand_retrieved_documents, to_contexts


def test_retrieval_results_become_numbered_contexts():
    contexts = to_contexts([
        {
            "id": "chunk-1",
            "document_id": "doc-1",
            "text": "BM25 performs lexical retrieval.",
            "score": 0.25,
            "rank": 1,
            "source_split": "test",
        }
    ])

    assert contexts[0].citation_id == 1
    assert contexts[0].chunk_id == "chunk-1"
    assert contexts[0].document_id == "doc-1"
    assert contexts[0].metadata == {"source_split": "test"}


def test_chunks_from_same_document_are_merged_into_one_context():
    contexts = to_contexts([
        {
            "id": "doc-1:chunk:0",
            "document_id": "doc-1",
            "chunk_index": 0,
            "text": "The first plotline is Rand's story.",
            "rank": 1,
        },
        {
            "id": "doc-1:chunk:1",
            "document_id": "doc-1",
            "chunk_index": 1,
            "text": "The second plotline is Egwene and Siuan's story.",
            "rank": 2,
        },
    ])

    assert len(contexts) == 1
    assert contexts[0].citation_id == 1
    assert "Rand" in contexts[0].text
    assert "Egwene and Siuan" in contexts[0].text


def test_retrieval_expands_all_chunks_from_retrieved_document():
    results = expand_retrieved_documents(
        [{"id": "doc-1:chunk:0", "document_id": "doc-1", "rank": 1}],
        [
            {"id": "doc-1:chunk:0", "document_id": "doc-1"},
            {"id": "doc-1:chunk:1", "document_id": "doc-1"},
            {"id": "doc-2:chunk:0", "document_id": "doc-2"},
        ],
    )

    assert [result["id"] for result in results] == [
        "doc-1:chunk:0",
        "doc-1:chunk:1",
    ]


def test_retrieval_does_not_expand_an_unselected_document():
    results = expand_retrieved_documents(
        [{"id": "doc-1:chunk:0", "document_id": "doc-1", "rank": 1}],
        [
            {"id": "doc-1:chunk:0", "document_id": "doc-1"},
            {"id": "doc-1:chunk:1", "document_id": "doc-1"},
            {"id": "doc-2:chunk:0", "document_id": "doc-2"},
        ],
        document_id="doc-1",
    )

    assert {result["document_id"] for result in results} == {"doc-1"}
