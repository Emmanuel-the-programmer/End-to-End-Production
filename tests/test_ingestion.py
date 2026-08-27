from pathlib import Path

import pytest

from app.ingestion import chunk_document, clean_text, extract_text


def test_clean_text_normalizes_whitespace():
    assert clean_text("  Annual\n\n leave\tpolicy.  ") == "Annual leave policy."


def test_chunk_document_records_metadata_and_overlap(tmp_path: Path):
    path = tmp_path / "leave_policy.txt"
    path.write_text("one two three four five six", encoding="utf-8")

    chunks = chunk_document(path, chunk_size=4, overlap=1)

    assert [chunk.text for chunk in chunks] == [
        "one two three four",
        "four five six",
    ]
    assert chunks[0].document_id == "leave_policy"
    assert chunks[0].document_type == "txt"
    assert chunks[0].chunk_id == "leave_policy:0"


def test_chunk_document_rejects_unsupported_files(tmp_path: Path):
    path = tmp_path / "notes.csv"
    path.write_text("not supported", encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported document type"):
        chunk_document(path)


def test_extract_text_reads_plain_text(tmp_path: Path):
    path = tmp_path / "notes.txt"
    path.write_text("Company leave policy", encoding="utf-8")

    assert extract_text(path) == "Company leave policy"
