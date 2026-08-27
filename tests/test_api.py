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
