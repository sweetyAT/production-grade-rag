"""Hybrid search: BM25 keyword index, Reciprocal Rank Fusion and the HYBRID_SEARCH switch."""
from types import SimpleNamespace

import pytest

import app.services.retrieval.keyword_search as kw
import app.services.retrieval.qdrant_service as qs
from app.config import settings

DOCS = [
    {"id": 1, "text": "A CronJob creates Jobs on a schedule. concurrencyPolicy Forbid skips runs.", "source": "cronjobs.docx"},
    {"id": 2, "text": "Set backoffLimit to control how often a failed Job is retried.", "source": "jobs.docx"},
    {"id": 3, "text": "Intel Xeon processors support AVX-512 vector instructions.", "source": "intel.pdf"},
]


def test_tokenize_keeps_technical_terms_and_drops_stopwords():
    assert kw.tokenize("How do I set ttlSecondsAfterFinished in k8s?") == ["set", "ttlsecondsafterfinished", "k8s"]


def test_bm25_ranks_exact_term_first():
    index = kw.BM25Index(DOCS)
    hits = index.search("What does backoffLimit do?")
    assert hits[0]["id"] == 2 and hits[0]["keyword_score"] > 0
    assert all(h["id"] != 3 for h in hits)          # no shared term -> not returned


def test_bm25_no_match_returns_empty():
    assert kw.BM25Index(DOCS).search("quantum entanglement") == []


def test_rrf_rewards_documents_found_by_both():
    fused = kw.reciprocal_rank_fusion([[1, 2, 3], [2, 4]], k=60)
    assert fused[0][0] == 2                         # rank 2 + rank 1 beats rank 1 alone
    assert {doc_id for doc_id, _ in fused} == {1, 2, 3, 4}


def _fake_dense(monkeypatch, ids_scores):
    points = [SimpleNamespace(id=i, score=s, payload={"text": f"dense {i}", "source": f"d{i}.docx"})
              for i, s in ids_scores]
    monkeypatch.setattr(qs, "embed_query", lambda q: [0.0])
    monkeypatch.setattr(qs.client, "query_points", lambda **kw_: SimpleNamespace(points=points))


def test_hybrid_off_is_plain_vector_search(monkeypatch):
    monkeypatch.setattr(settings, "HYBRID_SEARCH", False)
    _fake_dense(monkeypatch, [(10, 0.8), (11, 0.7)])
    monkeypatch.setattr(kw, "get_keyword_index", lambda: pytest.fail("keyword index must not be used"))
    out = qs.search_enterprise_knowledge("q", limit=5)
    assert [r["id"] for r in out] == [10, 11] and "match" not in out[0]


def test_hybrid_on_adds_keyword_only_hits(monkeypatch):
    monkeypatch.setattr(settings, "HYBRID_SEARCH", True)
    _fake_dense(monkeypatch, [(10, 0.8), (2, 0.6)])
    monkeypatch.setattr(kw, "get_keyword_index", lambda: kw.BM25Index(DOCS))
    out = qs.search_enterprise_knowledge("backoffLimit retries", limit=5)

    by_id = {r["id"]: r for r in out}
    assert out[0]["id"] == 2 and out[0]["match"] == "both"     # found by both -> ranked first
    assert by_id[10]["match"] == "vector" and by_id[10]["keyword_score"] is None
    # keyword-only results have no vector score
    assert all(r["score"] is None for r in out if r["match"] == "keyword")


def test_hybrid_falls_back_to_vector_if_keyword_index_fails(monkeypatch):
    monkeypatch.setattr(settings, "HYBRID_SEARCH", True)
    _fake_dense(monkeypatch, [(10, 0.8)])

    def broken():
        raise RuntimeError("scroll failed")

    monkeypatch.setattr(kw, "get_keyword_index", broken)
    out = qs.search_enterprise_knowledge("q", limit=5)
    assert [r["id"] for r in out] == [10]


def test_keyword_index_is_built_from_qdrant_scroll(monkeypatch):
    pages = [
        ([SimpleNamespace(id=1, payload={"text": "backoffLimit retries", "source": "a"})], "next"),
        ([SimpleNamespace(id=2, payload={"text": "cron schedule", "source": "b"})], None),
    ]
    monkeypatch.setattr(qs.client, "scroll", lambda **kw_: pages.pop(0))
    kw.reset_keyword_index()
    try:
        index = kw.get_keyword_index()
        assert len(index.docs) == 2
        assert index.search("backoffLimit")[0]["id"] == 1
    finally:
        kw.reset_keyword_index()
