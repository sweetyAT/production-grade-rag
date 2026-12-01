"""/search endpoint and the MCP server tools (HTTP calls mocked)."""
import pytest
from fastapi.testclient import TestClient

import app.main as main
from app.config import settings


# --- /search endpoint ---------------------------------------------------------
@pytest.fixture
def client(monkeypatch):
    import app.services.retrieval.search as search_mod

    def fake_search(q, candidates=15, top_n=5):
        return {"results": [{"text": "chunk", "source": "cronjobs.docx", "rerank_score": 0.97,
                             "vector_score": 0.71}], "top_score": 0.97, "relevant": True}

    monkeypatch.setattr(search_mod, "search_with_sources", fake_search)
    return TestClient(main.app)


def test_search_returns_sources(client, monkeypatch):
    monkeypatch.setattr(settings, "RAG_API_KEY", None)
    body = client.post("/search", json={"q": "cronjob restarts"}).json()
    assert body["results"][0]["source"] == "cronjobs.docx"
    assert body["relevant"] is True


def test_search_requires_key_when_configured(client, monkeypatch):
    monkeypatch.setattr(settings, "RAG_API_KEY", "secret")
    assert client.post("/search", json={"q": "x"}).status_code == 401


def test_search_validates_top_k(client, monkeypatch):
    monkeypatch.setattr(settings, "RAG_API_KEY", None)
    assert client.post("/search", json={"q": "x", "top_k": 50}).status_code == 422


# --- MCP tools ----------------------------------------------------------------
mcp_server = pytest.importorskip("mcp_server.server")


def test_search_docs_formats_results(monkeypatch):
    monkeypatch.setattr(mcp_server, "_post", lambda path, payload: {
        "results": [{"text": "Use kubectl get jobs", "source": "monitor_job.docx", "rerank_score": 0.93}],
        "top_score": 0.93, "relevant": True})
    out = mcp_server.search_docs("check job status")
    assert "monitor_job.docx" in out and "kubectl get jobs" in out


def test_search_docs_flags_irrelevant(monkeypatch):
    monkeypatch.setattr(mcp_server, "_post", lambda path, payload: {
        "results": [{"text": "x", "source": "noise.pdf", "rerank_score": 0.01}],
        "top_score": 0.01, "relevant": False})
    assert "probably does not cover" in mcp_server.search_docs("nvidia gpu")


def test_ask_docs_returns_answer_and_steps(monkeypatch):
    seen = {}

    def fake_post(path, payload):
        seen.update(path=path, payload=payload)
        return {"answer": "Set restartPolicy to OnFailure.", "thought_process": ["Intent: Technical"]}

    monkeypatch.setattr(mcp_server, "_post", fake_post)
    out = mcp_server.ask_docs("How do CronJobs restart pods?")
    assert seen["path"] == "/query"
    assert "OnFailure" in out and "Intent: Technical" in out
