"""Tests for FastAPI endpoints."""

import os
import tempfile

import pytest
from fastapi.testclient import TestClient

from hiz_agent.api.app import create_app
from hiz_agent.config import Settings


@pytest.fixture
def client() -> TestClient:
    """Create a test client with isolated storage."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "test.db")
        chroma_path = os.path.join(tmpdir, "chroma")
        settings = Settings(
            openai_api_key="test-key",
            database_url=f"sqlite:///{db_path}",
            chroma_persist_dir=chroma_path,
        )
        app = create_app(settings)
        yield TestClient(app)


def test_health_endpoint(client: TestClient) -> None:
    """Health endpoint should return ok."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_memory_ingest_and_search(client: TestClient) -> None:
    """Memory endpoints should ingest and search documents."""
    ingest = client.post(
        "/memory/ingest",
        json={"texts": ["hizAgent supports RAG retrieval."], "source": "docs"},
    )
    assert ingest.status_code == 200
    search = client.get("/memory/search", params={"query": "RAG", "top_k": 1})
    assert search.status_code == 200
    results = search.json()["results"]
    assert len(results) >= 1
    assert "RAG" in results[0]["text"]


def test_chat_endpoint_with_mocked_agent(client: TestClient, mocker) -> None:
    """Chat endpoint should return an answer from the agent loop."""
    from hiz_agent.agent.loop import AgentResult

    mock_result = AgentResult(answer="mocked answer", messages=[], steps=[], trace_id="t1")

    class DummyAgent:
        tools = None

        def run(self, message, history=None):  # noqa: ANN001
            return mock_result

    mocker.patch("hiz_agent.api.app.build_agent_from_settings", return_value=DummyAgent())

    response = client.post("/chat", json={"message": "hello"})
    assert response.status_code == 200
    payload = response.json()
    assert payload["answer"] == "mocked answer"
    assert "session_id" in payload
