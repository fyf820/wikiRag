import json

import pytest

from chunking.chunker import chunk_document, iter_documents
from chunking.prepare_chunks import prepare_chunks


def document(text="Short document.", document_id="doc-1", **extra):
    return {
        "id": document_id,
        "source_dataset": "test/dataset",
        "source_split": "train",
        "source_row": 0,
        "text": text,
        "metadata": {"category": "test", **extra},
    }


def test_empty_document_has_no_chunks():
    assert chunk_document(document(" \n\t ")) == []


def test_short_document_is_one_chunk():
    chunks = chunk_document(document())
    assert len(chunks) == 1
    assert chunks[0]["text"] == "Short document."
    assert chunks[0]["document_id"] == "doc-1"


def test_document_and_chunk_edges_are_trimmed():
    chunks = chunk_document(document("  \nFirst part.\n\nSecond part. \n  "), chunk_size=13, overlap=2)

    assert all(chunk["text"] == chunk["text"].strip() for chunk in chunks)
    assert chunks[0]["text"] == "First part."


def test_invalid_chunk_configuration():
    with pytest.raises(ValueError, match="chunk_size"):
        chunk_document(document("text"), chunk_size=0)
    with pytest.raises(ValueError, match="overlap"):
        chunk_document(document("text"), overlap=-1)
    with pytest.raises(ValueError, match="overlap"):
        chunk_document(document("text"), chunk_size=10, overlap=10)


def test_long_document_has_sequential_stable_ids():
    text = "First paragraph with useful information.\n\n" + "Sentence text. " * 100
    chunks = chunk_document(document(text), chunk_size=200, overlap=20)
    assert [chunk["chunk_index"] for chunk in chunks] == list(range(len(chunks)))
    assert [chunk["id"] for chunk in chunks] == [
        f"doc-1:chunk:{index}" for index in range(len(chunks))
    ]
    assert all(chunk["text"].strip() for chunk in chunks)


def test_metadata_is_preserved():
    chunk = chunk_document(document(), chunk_size=800, overlap=100)[0]
    assert chunk["metadata"] == {"category": "test"}
    assert chunk["source_dataset"] == "test/dataset"


def test_chunks_have_overlapping_text():
    text = "A" * 30 + " " + "B" * 30 + " " + "C" * 30
    chunks = chunk_document(document(text), chunk_size=30, overlap=10)
    assert len(chunks) >= 2
    first_end = chunks[0]["end_char"]
    for previous, current in zip(chunks, chunks[1:]):
        overlap_start = previous["end_char"] - 10
        assert previous["text"][-10:] == text[overlap_start:first_end][-10:]
        assert current["text"].startswith(previous["text"][-10:])
        first_end = current["end_char"]


def test_prepare_chunks_is_deterministic(tmp_path):
    input_path = tmp_path / "documents.jsonl"
    output_one = tmp_path / "chunks-1.jsonl"
    output_two = tmp_path / "chunks-2.jsonl"

    rows = [document("A short first document."), document("Another document.", "doc-2")]
    input_path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")

    prepare_chunks(input_path, output_one, 800, 100)
    prepare_chunks(input_path, output_two, 800, 100)

    assert output_one.read_bytes() == output_two.read_bytes()
    assert len(list(iter_documents(str(output_one)))) == 2
