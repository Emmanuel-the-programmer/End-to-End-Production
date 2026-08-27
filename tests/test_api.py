from types import SimpleNamespace

from fastapi.testclient import TestClient

from app.api import app, get_session


class FakeSession:
    def close(self):
        pass


def override_session():
    yield FakeSession()


app.dependency_overrides[get_session] = override_session
client = TestClient(app)


def test_health_check():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_search_returns_chunk_metadata(monkeypatch):
    record = SimpleNamespace(
        chunk_id="policy:0",
        document_id="policy",
        document_name="policy.txt",
        document_type="txt",
        chunk_index=0,
        text="Annual leave policy.",
        page_number=None,
    )
    monkeypatch.setattr("app.api.search_similar_chunks", lambda *args, **kwargs: [record])

    response = client.post("/search", json={"query": "leave", "limit": 3})

    assert response.status_code == 200
    assert response.json() == {
        "query": "leave",
        "results": [
            {
                "chunk_id": "policy:0",
                "document_id": "policy",
                "document_name": "policy.txt",
                "document_type": "txt",
                "chunk_index": 0,
                "text": "Annual leave policy.",
                "page_number": None,
            }
        ],
    }


def test_search_rejects_empty_query():
    response = client.post("/search", json={"query": ""})

    assert response.status_code == 422


def test_search_rejects_invalid_limit():
    response = client.post("/search", json={"query": "leave", "limit": 51})

    assert response.status_code == 422


def test_answer_returns_grounded_text_and_citations(monkeypatch):
    record = SimpleNamespace(
        chunk_id="policy:0",
        document_id="policy",
        document_name="policy.txt",
        document_type="txt",
        chunk_index=0,
        text="Employees receive twenty days of annual leave.",
        page_number=2,
    )
    monkeypatch.setattr("app.api.search_similar_chunks", lambda *args, **kwargs: [record])

    response = client.post("/answer", json={"query": "How much leave?"})

    assert response.status_code == 200
    payload = response.json()
    assert "Employees receive twenty days" in payload["answer"]
    assert payload["citations"] == [
        {
            "citation_id": "[1]",
            "chunk_id": "policy:0",
            "document_name": "policy.txt",
            "page_number": 2,
        }
    ]


def test_answer_reports_when_no_context_is_found(monkeypatch):
    monkeypatch.setattr("app.api.search_similar_chunks", lambda *args, **kwargs: [])

    response = client.post("/answer", json={"query": "unknown policy"})

    assert response.status_code == 200
    assert response.json()["citations"] == []
    assert "could not find" in response.json()["answer"]
