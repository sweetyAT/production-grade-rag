"""Planner routing, relevance threshold and the not-found answer."""
from types import SimpleNamespace

import pytest

import app.agents.nodes.planner as planner
import app.agents.nodes.responder as responder
import app.agents.nodes.retriever as retriever
from app.config import settings


def state(query="How does HPA work?", documents=None):
    return {
        "messages": [{"role": "user", "content": query}],
        "current_query": query,
        "documents": documents or [],
        "plan": ["Start"],
        "status": "",
    }


# --- Planner ---------------------------------------------------------------
@pytest.mark.parametrize("llm_output", ["CONVERSATIONAL", "CONVERSATIONAL.", "Conversational", '"CONVERSATIONAL"'])
def test_planner_routes_conversational_variants(monkeypatch, llm_output):
    monkeypatch.setattr(planner, "llm", SimpleNamespace(invoke=lambda p: SimpleNamespace(content=llm_output)))
    assert planner.planner_node(state("my name is Sweety"))["current_query"] == "CONVERSATIONAL"


def test_planner_returns_search_query_for_technical(monkeypatch):
    monkeypatch.setattr(planner, "llm", SimpleNamespace(
        invoke=lambda p: SimpleNamespace(content="Kubernetes Horizontal Pod Autoscaler mechanism")))
    out = planner.planner_node(state())
    assert out["current_query"] == "Kubernetes Horizontal Pod Autoscaler mechanism"
    assert "Intent: Technical" in out["plan"]


# --- Retriever: relevance threshold ----------------------------------------
def _patch_retrieval(monkeypatch, top_score):
    monkeypatch.setattr(retriever, "search_enterprise_knowledge",
                        lambda q, limit=15: [{"content": "chunk A"}, {"content": "chunk B"}])
    monkeypatch.setattr(retriever, "rerank_with_scores",
                        lambda q, docs, top_n=5: [{"text": "chunk A", "score": top_score},
                                                  {"text": "chunk B", "score": 0.01}])


def test_low_score_passes_no_context(monkeypatch):
    _patch_retrieval(monkeypatch, top_score=0.10)
    out = retriever.retrieve_node(state())
    assert out["documents"] == []
    assert any("Relevance check: failed" in step for step in out["plan"])


def test_high_score_passes_context(monkeypatch):
    _patch_retrieval(monkeypatch, top_score=0.95)
    out = retriever.retrieve_node(state())
    assert out["documents"][0] == "CONTENT: chunk A"


def test_threshold_value_is_used(monkeypatch):
    monkeypatch.setattr(settings, "RERANK_SCORE_THRESHOLD", 0.99)
    _patch_retrieval(monkeypatch, top_score=0.95)
    assert retriever.retrieve_node(state())["documents"] == []


# --- Responder: not-found answer without LLM call ---------------------------
def test_responder_skips_llm_without_context(monkeypatch):
    def must_not_be_called(*a, **k):
        raise AssertionError("LLM must not be called when there is no context")

    monkeypatch.setattr(responder.portkey_client.chat.completions, "create", must_not_be_called)
    out = responder.generate_node(state(documents=[]))
    assert out["final_answer"] == responder.NOT_FOUND_ANSWER
    assert "LLM: Skipped (no relevant context)" in out["plan"]


@pytest.mark.parametrize("raw, expected", [
    ("Databricks job failure handling.Databricks job failure handling.", "Databricks job failure handling."),
    ("CronJob restart policy\nCronJob restart policy", "CronJob restart policy"),
    ('"Kubernetes Job backoffLimit"', "Kubernetes Job backoffLimit"),
    ("Kubernetes CronJob schedule", "Kubernetes CronJob schedule"),
])
def test_clean_search_query_removes_repetition(raw, expected):
    assert planner.clean_search_query(raw) == expected


def test_planner_uses_cleaned_query(monkeypatch):
    monkeypatch.setattr(planner, "llm", SimpleNamespace(
        invoke=lambda p: SimpleNamespace(content="Job retries.Job retries.")))
    out = planner.planner_node(state())
    assert out["current_query"] == "Job retries."
    assert out["plan"][1] == "Search Term: Job retries."


def test_responder_uses_system_prompt_and_only_previous_questions(monkeypatch):
    captured = {}

    def fake_create(messages, temperature=None, **kw):
        captured["messages"] = messages
        msg = SimpleNamespace(content="short answer")
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])

    monkeypatch.setattr(responder.portkey_client.chat.completions, "create", fake_create)
    st = {
        "messages": [
            {"role": "user", "content": "How do CronJobs work?"},
            {"role": "assistant", "content": "OLD LONG ANSWER WITH TABLES"},
            {"role": "user", "content": "And what about Jobs?"},
        ],
        "current_query": "Kubernetes Job restart policy",
        "documents": ["CONTENT: Jobs support OnFailure and Never."],
        "plan": ["Start"],
        "status": "",
    }
    out = responder.generate_node(st)

    system, user = captured["messages"]
    assert system["role"] == "system" and "ONLY the TECHNICAL CONTEXT" in system["content"]
    assert "How do CronJobs work?" in user["content"]
    assert "And what about Jobs?" in user["content"]
    assert "OLD LONG ANSWER" not in user["content"]
    assert out["final_answer"] == "short answer"
