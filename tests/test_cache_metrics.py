"""Answer/guard caching and per-request latency, token and cost metrics."""
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import app.agents.nodes.responder as responder
import app.guardrails.classifier as classifier
import app.main as main
from app.config import settings
from app.services import metrics
from app.services.cache import TTLCache, answer_cache, guard_cache, make_key


@pytest.fixture
def cache_on(monkeypatch):
    monkeypatch.setattr(settings, "CACHE_ENABLED", True)
    answer_cache.clear()
    guard_cache.clear()
    yield
    answer_cache.clear()
    guard_cache.clear()


def _groq_reply(text, prompt_tokens=100, completion_tokens=20):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
        usage=SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens),
    )


# ---------- TTLCache ----------

def test_cache_set_get_and_disabled(monkeypatch, cache_on):
    c = TTLCache(max_entries=10, ttl_seconds=60)
    c.set("k", "v")
    assert c.get("k") == "v" and c.hits == 1
    monkeypatch.setattr(settings, "CACHE_ENABLED", False)
    assert c.get("k") is None


def test_cache_expires_and_evicts(monkeypatch, cache_on):
    c = TTLCache(max_entries=2, ttl_seconds=0)
    c.set("a", 1)
    assert c.get("a") is None          # ttl 0 -> already expired
    c = TTLCache(max_entries=2, ttl_seconds=60)
    c.set("a", 1); c.set("b", 2); c.set("c", 3)
    assert c.get("a") is None and c.get("c") == 3 and len(c) == 2


def test_make_key_ignores_case_and_spacing():
    assert make_key("How do  CronJobs work?") == make_key("how do cronjobs work?")
    assert make_key("a", "b") != make_key("ab", "")


# ---------- responder cache ----------

def _technical_state():
    return {
        "messages": [{"role": "user", "content": "How do Jobs restart Pods?"}],
        "current_query": "Job restart policy",
        "documents": ["CONTENT: Jobs support OnFailure and Never."],
        "plan": ["Start"],
        "status": "",
    }


def test_second_identical_question_is_served_from_cache(monkeypatch, cache_on):
    calls = []

    def fake_create(messages, **kw):
        calls.append(1)
        return _groq_reply("OnFailure or Never.")

    monkeypatch.setattr(responder.llm_client.chat.completions, "create", fake_create)
    first = responder.generate_node(_technical_state())
    second = responder.generate_node(_technical_state())

    assert len(calls) == 1
    assert first["final_answer"] == second["final_answer"] == "OnFailure or Never."
    assert "Cache: Hit ⚡" in second["plan"]


def test_different_context_is_not_a_cache_hit(monkeypatch, cache_on):
    calls = []
    monkeypatch.setattr(responder.llm_client.chat.completions, "create",
                        lambda messages, **kw: calls.append(1) or _groq_reply("x"))
    responder.generate_node(_technical_state())
    other = _technical_state()
    other["documents"] = ["CONTENT: different chunk"]
    responder.generate_node(other)
    assert len(calls) == 2


# ---------- guard cache ----------

def test_guard_label_is_cached(monkeypatch, cache_on):
    calls = []

    class FakeCompletions:
        def create(self, **kw):
            calls.append(1)
            return _groq_reply('{"label": "allowed"}')

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    monkeypatch.setattr(classifier, "_get_client", lambda: fake_client)
    assert classifier.classify("How do CronJobs work?") == "allowed"
    assert classifier.classify("How do CronJobs work?") == "allowed"
    assert len(calls) == 1


def test_fail_open_label_is_not_cached(monkeypatch, cache_on):
    class Broken:
        def create(self, **kw):
            raise RuntimeError("rate limit")

    monkeypatch.setattr(classifier, "_get_client",
                        lambda: SimpleNamespace(chat=SimpleNamespace(completions=Broken())))
    assert classifier.classify("hello there") == classifier.ALLOWED_LABEL
    assert len(guard_cache) == 0


# ---------- metrics ----------

def test_metrics_tokens_and_cost():
    m = metrics.start_request()
    metrics.record_llm_call("responder", "openai/gpt-oss-120b", 1_000_000, 0)
    metrics.record_llm_call("guard", "openai/gpt-oss-20b", 0, 1_000_000)
    s = metrics.finish_request(m)
    assert s["llm_calls"] == 2
    assert s["input_tokens"] == 1_000_000 and s["output_tokens"] == 1_000_000
    assert s["estimated_cost_usd"] == pytest.approx(0.15 + 0.30)
    assert s["latency_ms"] >= 0
    assert metrics.describe(s).startswith("Metrics: ")


def test_query_returns_metrics_and_stats(monkeypatch):
    monkeypatch.setattr(main, "guard", lambda q: (False, None))

    class FakeAgent:
        def invoke(self, state, config=None):
            metrics.record_llm_call("responder", "openai/gpt-oss-120b", 500, 50)
            return {"final_answer": "ok", "plan": ["Start"], "status": "ok", "documents": []}

    monkeypatch.setattr(main, "rag_agent", FakeAgent())
    client = TestClient(main.app)
    before = client.get("/stats").json()["requests"]
    body = client.post("/query", json={"q": "How do CronJobs work?"}).json()

    assert body["metrics"]["llm_calls"] == 1
    assert body["metrics"]["input_tokens"] == 500
    assert body["thought_process"][-1].startswith("Metrics: ")
    stats = client.get("/stats").json()
    assert stats["requests"] == before + 1
    assert "cache_entries" in stats


def test_stage_timing_and_percentiles():
    import time as _t
    m = metrics.start_request()
    with metrics.stage("planner"):
        _t.sleep(0.02)
    with metrics.stage("planner"):          # same stage twice -> added up
        _t.sleep(0.01)
    with metrics.stage("search"):
        pass
    s = metrics.finish_request(m)
    assert s["stages_ms"]["planner"] >= 25
    assert "search" in s["stages_ms"]
    assert s["latency_ms"] >= s["stages_ms"]["planner"] - 1   # both rounded to whole ms


def test_stage_outside_request_is_noop():
    metrics._current.set(None)
    with metrics.stage("planner"):
        pass   # must not raise


def test_percentile_nearest_rank():
    values = list(range(1, 101))            # 1..100
    assert metrics.percentile(values, 50) == 50
    assert metrics.percentile(values, 95) == 95
    assert metrics.percentile([], 95) == 0
    assert metrics.percentile([7], 95) == 7


def test_stats_reports_percentiles_and_stage_averages(monkeypatch):
    monkeypatch.setattr(main, "guard", lambda q: (False, None))

    class FakeAgent:
        def invoke(self, state, config=None):
            with metrics.stage("responder"):
                pass
            return {"final_answer": "ok", "plan": ["Start"], "status": "ok", "documents": []}

    monkeypatch.setattr(main, "rag_agent", FakeAgent())
    client = TestClient(main.app)
    body = client.post("/query", json={"q": "How do CronJobs work?"}).json()
    assert {"guardrails", "responder"} <= set(body["metrics"]["stages_ms"])
    stats = client.get("/stats").json()
    assert stats["p95_latency_ms"] >= stats["p50_latency_ms"] >= 0
    assert "responder" in stats["avg_stage_ms"]
