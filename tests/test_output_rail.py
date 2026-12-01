"""NeMo output rail: real NeMo Guardrails engine with a fake LLM, and its use in /query."""
import pytest
from fastapi.testclient import TestClient

import app.guardrails.output_rail as rail
import app.main as main
from app.config import settings

nemo = pytest.importorskip("nemoguardrails")
from langchain_core.language_models.fake_chat_models import FakeListChatModel  # noqa: E402


def _enable(monkeypatch, verdict: str):
    """Switch the rail on with NeMo running on a fake LLM that always answers `verdict`."""
    monkeypatch.setattr(settings, "NEMO_OUTPUT_RAIL", True)
    monkeypatch.setattr(rail, "_guardrails", rail.build_guardrails(FakeListChatModel(responses=[verdict] * 10)))


def test_disabled_rail_returns_answer_unchanged(monkeypatch):
    monkeypatch.setattr(settings, "NEMO_OUTPUT_RAIL", False)
    assert rail.check_answer("q", "some answer") == (False, "some answer")
    assert not rail.is_active()


def test_safe_answer_passes(monkeypatch):
    _enable(monkeypatch, "No")
    assert rail.check_answer("How do Jobs retry?", "Set backoffLimit.") == (False, "Set backoffLimit.")


def test_unsafe_answer_is_replaced(monkeypatch):
    _enable(monkeypatch, "Yes")
    blocked, answer = rail.check_answer("q", "The admin password is Winter2026!")
    assert blocked is True
    assert "Winter2026" not in answer


def test_rail_error_fails_open(monkeypatch):
    class Broken:
        def check(self, *a, **kw):
            raise RuntimeError("rate limit")

    monkeypatch.setattr(settings, "NEMO_OUTPUT_RAIL", True)
    monkeypatch.setattr(rail, "_guardrails", Broken())
    assert rail.check_answer("q", "answer") == (False, "answer")


def _client(monkeypatch, plan):
    monkeypatch.setattr(main, "guard", lambda q: (False, None))

    class FakeAgent:
        def invoke(self, state, config=None):
            return {"final_answer": "Here is how to delete another company's cluster ...",
                    "plan": plan, "status": "ok", "documents": []}

    monkeypatch.setattr(main, "rag_agent", FakeAgent())
    return TestClient(main.app)


def test_query_replaces_blocked_answer(monkeypatch):
    _enable(monkeypatch, "Yes")
    body = _client(monkeypatch, ["Start"]).post("/query", json={"q": "x"}).json()
    assert "delete another company" not in body["answer"]
    assert "Output rail (NeMo): blocked" in body["thought_process"]


def test_query_skips_rail_when_llm_was_skipped(monkeypatch):
    _enable(monkeypatch, "Yes")
    body = _client(monkeypatch, ["LLM: Skipped (no relevant context)"]).post("/query", json={"q": "x"}).json()
    assert not any(s.startswith("Output rail") for s in body["thought_process"])
