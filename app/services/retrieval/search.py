"""
Retrieval without generation: vector (or hybrid) search + FlashRank reranking, keeping the
source file and both scores for every chunk. Used by the /search endpoint
(and through it by the MCP server). Makes no LLM call.
"""
import logfire
from flashrank import RerankRequest

from app.config import settings
from app.services.retrieval.qdrant_service import search_enterprise_knowledge
from app.services.retrieval.ranking_service import _get_ranker


def _round(x):
    return None if x is None else round(float(x), 4)


def search_with_sources(query: str, candidates: int = 15, top_n: int = 5) -> dict:
    """
    Returns:
        {
          "results": [{"text", "source", "rerank_score", "vector_score"}, ...]  (best first),
          "top_score": float | None,
          "relevant": bool   # top_score >= RERANK_SCORE_THRESHOLD
        }
    """
    with logfire.span("🔎 Search (no LLM)", query=query[:80]):
        hits = search_enterprise_knowledge(query, limit=candidates)
        if not hits:
            return {"results": [], "top_score": None, "relevant": False}

        passages = [{"id": i, "text": h["content"]} for i, h in enumerate(hits)]
        try:
            ranked = _get_ranker().rerank(RerankRequest(query=query, passages=passages))[:top_n]
            results = [
                {
                    "text": hits[r["id"]]["content"],
                    "source": hits[r["id"]]["source"],
                    "rerank_score": round(float(r["score"]), 4),
                    "vector_score": _round(hits[r["id"]].get("score")),
                    **({"match": hits[r["id"]]["match"]} if "match" in hits[r["id"]] else {}),
                }
                for r in ranked
            ]
        except Exception as e:  # reranker unavailable -> keep vector-search order
            logfire.error(f"❌ Reranking failed in /search: {e}")
            results = [
                {"text": h["content"], "source": h["source"], "rerank_score": None,
                 "vector_score": _round(h.get("score"))}
                for h in hits[:top_n]
            ]

        top = results[0]["rerank_score"]
        relevant = top is None or top >= settings.RERANK_SCORE_THRESHOLD
        logfire.info(f"Search returned {len(results)} chunks, top score {top}, relevant={relevant}")
        return {"results": results, "top_score": top, "relevant": relevant}
