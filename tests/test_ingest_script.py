from pathlib import Path

from scripts.ingest_documents import find_documents


def test_find_documents_returns_supported_files_in_order(tmp_path: Path):
    (tmp_path / "z_policy.txt").write_text("text", encoding="utf-8")
    (tmp_path / "a_handbook.PDF").write_bytes(b"pdf")
    (tmp_path / "ignored.csv").write_text("csv", encoding="utf-8")
    (tmp_path / "nested").mkdir()

    assert find_documents(tmp_path) == [
        tmp_path / "a_handbook.PDF",
        tmp_path / "z_policy.txt",
    ]


def test_find_documents_handles_missing_directory(tmp_path: Path):
    assert find_documents(tmp_path / "missing") == []
