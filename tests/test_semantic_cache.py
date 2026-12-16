"""Semantic cache: hits for similar queries, misses for different ones, per language, off by default."""
from types import SimpleNamespace

import pytest

import app.services.semantic_cache as sc
import app.agents.nodes.retriever as retriever
import app.agents.nodes.responder as responder

VECTORS = {
    "kubernetes cronjob how it works": [1.0, 0.0, 0.0],
    "how do kubernetes cronjobs work": [0.99, 0.10, 0.0],   # cosine ~0.995 -> hit
    "kubernetes job restart policy": [0.0, 1.0, 0.0],        # cosine 0 -> miss
}


@pytest.fixture
def cache_on(monkeypatch):
    monkeypatch.setattr(sc.settings, "CACHE_ENABLED", True)
    monkeypatch.setattr(sc.settings, "SEMANTIC_CACHE_ENABLED", True)
    monkeypatch.setattr(sc.settings, "SEMANTIC_CACHE_THRESHOLD", 0.95)
    monkeypatch.setattr(sc, "embed_query", lambda q: VECTORS[q])
    sc.semantic_cache.clear()
    yield
    sc.semantic_cache.clear()


def test_off_by_default():
    assert sc.is_enabled() is False
    assert sc.check("kubernetes cronjob how it works", "How do CronJobs work?") == (None, None)


def test_similar_query_hits(cache_on):
    sc.remember("kubernetes cronjob how it works", "How do CronJobs work?", "ANSWER", ["CONTENT: x"])
    hit, sim = sc.check("how do kubernetes cronjobs work", "Explain CronJobs")
    assert hit["answer"] == "ANSWER" and hit["documents"] == ["CONTENT: x"]
    assert sim >= 0.95


def test_different_query_misses(cache_on):
    sc.remember("kubernetes cronjob how it works", "How do CronJobs work?", "ANSWER", [])
    hit, sim = sc.check("kubernetes job restart policy", "What is the Job restart policy?")
    assert hit is None and sim < 0.95


def test_languages_are_kept_apart(cache_on):
    sc.remember("kubernetes cronjob how it works", "How do CronJobs work?", "ENGLISH ANSWER", [])
    hit, _ = sc.check("how do kubernetes cronjobs work", "Wie funktionieren CronJobs?")
    assert hit is None


def test_not_covered_answers_are_not_stored(cache_on):
    sc.remember("kubernetes cronjob how it works", "How do CronJobs work?",
                "The documentation I have access to does not cover this.", [])
    assert len(sc.semantic_cache) == 0


def test_entries_expire(cache_on, monkeypatch):
    sc.remember("kubernetes cronjob how it works", "How do CronJobs work?", "ANSWER", [])
    monkeypatch.setattr(sc.time, "time", lambda: 10**12)  # far in the future
    hit, _ = sc.check("kubernetes cronjob how it works", "How do CronJobs work?")
    assert hit is None


def test_retriever_hit_skips_search_and_responder_reuses_answer(cache_on, monkeypatch):
    sc.remember("kubernetes cronjob how it works", "How do CronJobs work?", "CACHED", ["CONTENT: x"])

    def must_not_be_called(*a, **k):
        raise AssertionError("must not be called on a semantic cache hit")

    monkeypatch.setattr(retriever, "search_enterprise_knowledge", must_not_be_called)
    monkeypatch.setattr(responder.llm_client.chat.completions, "create", must_not_be_called)

    state = {"messages": [{"role": "user", "content": "Explain CronJobs"}],
             "current_query": "how do kubernetes cronjobs work", "documents": [], "plan": ["Start"], "status": ""}
    out = retriever.retrieve_node(state)
    assert out["cached_answer"] == "CACHED"
    assert any(s.startswith("Cache: semantic hit") for s in out["plan"])

    state.update(out)
    assert responder.generate_node(state)["final_answer"] == "CACHED"
