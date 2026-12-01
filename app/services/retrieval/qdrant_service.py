import logfire
from qdrant_client import QdrantClient
from qdrant_client.http import models
from app.config import settings
from app.services.retrieval.embedding import embed_query


# Initialize Qdrant Client
client = QdrantClient(
    url=settings.QDRANT_URL,
    api_key=settings.QDRANT_API_KEY
)

def _vector_search(query: str, limit: int) -> list[dict]:
    query_vector = embed_query(query)
    response = client.query_points(
        collection_name=settings.QDRANT_COLLECTION,
        query=query_vector,
        limit=limit,
        with_payload=True,
    )
    return [
        {
            "id": res.id,
            "content": res.payload.get("text", ""),
            "source": res.payload.get("source", "Unknown"),
            "score": res.score,
        }
        for res in response.points
    ]


def _hybrid_search(query: str, limit: int) -> list[dict]:
    """Vector search + BM25 keyword search, combined with Reciprocal Rank Fusion."""
    from app.services.retrieval.keyword_search import get_keyword_index, reciprocal_rank_fusion

    dense = _vector_search(query, limit)
    try:
        keyword = get_keyword_index().search(query, limit=limit)
    except Exception as e:  # keyword side unavailable -> plain vector search
        logfire.error(f"❌ BM25 keyword search failed, using vector search only: {e}")
        return dense

    by_id = {d["id"]: d for d in dense}
    kw_by_id = {k["id"]: k for k in keyword}
    fused = reciprocal_rank_fusion(
        [[d["id"] for d in dense], [k["id"] for k in keyword]], k=settings.HYBRID_RRF_K
    )[:limit]

    results = []
    for doc_id, rrf in fused:
        d, kw = by_id.get(doc_id), kw_by_id.get(doc_id)
        results.append({
            "id": doc_id,
            "content": d["content"] if d else kw["text"],
            "source": (d or kw)["source"],
            "score": d["score"] if d else None,          # vector score (None = found by keywords only)
            "keyword_score": kw["keyword_score"] if kw else None,
            "rrf_score": round(rrf, 5),
            "match": "both" if d and kw else ("vector" if d else "keyword"),
        })
    keyword_only = sum(1 for r in results if r["match"] == "keyword")
    logfire.info(
        f"Hybrid search: {len(dense)} vector + {len(keyword)} keyword hits -> {len(results)} fused "
        f"({keyword_only} found by keywords only)"
    )
    return results


def search_enterprise_knowledge(query: str, limit: int = 8):
    """
    Candidate search in the enterprise knowledge base (reranked afterwards by FlashRank).
    HYBRID_SEARCH=false: vector search only. HYBRID_SEARCH=true: vector + BM25 keyword search (RRF).
    """
    try:
        if settings.HYBRID_SEARCH:
            return _hybrid_search(query, limit)
        return _vector_search(query, limit)
    except Exception as e:
        logfire.error(f"❌ Qdrant Search Failed: {e}")
        return []
