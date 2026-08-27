"""Tests for embeddings and storage functionality."""

from pathlib import Path

import pytest

from app import embeddings
from app.database import DocumentChunkRecord
from app.storage import StorageResult, search_similar_chunks, store_document


class FakeModel:
    def encode(self, texts, convert_to_numpy=True):
        if isinstance(texts, str):
            return [0.0, 1.0, 2.0]
        return [[float(index), 1.0, 2.0] for index, _ in enumerate(texts)]


class FakeSession:
    def __init__(self):
        self.records = []
        self.committed = False

    def add(self, record):
        self.records.append(record)

    def commit(self):
        self.committed = True


@pytest.fixture(autouse=True)
def fake_embedding_model(monkeypatch):
    monkeypatch.setattr(embeddings, "get_embeddings_model", lambda *args: FakeModel())


def test_embed_text_returns_vector():
    embedding = embeddings.embed_text("This is a test document.")

    assert embedding == [0.0, 1.0, 2.0]


def test_embed_batch_returns_multiple_vectors():
    embeddings_result = embeddings.embed_batch(["Annual leave", "Health benefits"])

    assert embeddings_result == [[0.0, 1.0, 2.0], [1.0, 1.0, 2.0]]


def test_embed_batch_empty_list():
    assert embeddings.embed_batch([]) == []


def test_store_document_creates_records(tmp_path: Path):
    path = tmp_path / "policy.txt"
    path.write_text("Annual leave policy. Employees get twenty days.", encoding="utf-8")
    session = FakeSession()

    result = store_document(path, session)

    assert isinstance(result, StorageResult)
    assert result.chunks_stored == 1
    assert session.committed is True
    assert session.records[0].chunk_id == "policy:0"
    assert session.records[0].embedding == [0.0, 1.0, 2.0]


def test_store_document_empty_file(tmp_path: Path):
    path = tmp_path / "empty.txt"

    path.write_text("", encoding="utf-8")
    result = store_document(path, FakeSession())

    assert result == StorageResult(chunks_stored=0, document_id="empty", document_name="empty.txt")


def test_search_similar_chunks_builds_vector_query(monkeypatch):
    query_embedding = [0.1, 0.2, 0.3]
    monkeypatch.setattr("app.storage.embed_batch", lambda texts, model_name=None: [query_embedding])

    class Query:
        def order_by(self, expression):
            self.expression = expression
            return self

        def limit(self, value):
            self.limit_value = value
            return self

        def all(self):
            return [DocumentChunkRecord(chunk_id="policy:0")]

    class SearchSession:
        def query(self, model):
            return Query()

    results = search_similar_chunks("vacation days", SearchSession(), limit=2)

    assert len(results) == 1
    assert results[0].chunk_id == "policy:0"
