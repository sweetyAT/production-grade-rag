"""
Keyword search (BM25) over all chunks in the Qdrant collection, for hybrid search.

Why: vector search finds passages with similar *meaning* but can miss exact terms such as
`backoffLimit`, `concurrencyPolicy`, error codes or CLI flags. BM25 scores exact word matches.
Both result lists are combined with Reciprocal Rank Fusion (qdrant_service.py) and then reranked
by FlashRank as before.

The collection is small (about 100 chunks), so the index is built in memory from the chunk texts
on first use; no re-indexing of Qdrant and no extra dependency is needed. After new documents are
ingested, restart the API (or call reset_keyword_index()) to rebuild it.
"""
import math
import re
import threading
from collections import Counter

import logfire

_TOKEN = re.compile(r"[a-z0-9]+(?:[._\-][a-z0-9]+)*")
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for", "from", "how",
    "i", "if", "in", "is", "it", "of", "on", "or", "that", "the", "this", "to", "what", "when",
    "where", "which", "who", "why", "with", "you", "your",
}


def tokenize(text: str) -> list[str]:
    """Lower-case words; keeps technical tokens like `nginx:1.25` parts, `ttl-seconds`, `k8s`."""
    return [t for t in _TOKEN.findall((text or "").lower()) if t not in _STOPWORDS]


class BM25Index:
    """Okapi BM25 (k1=1.5, b=0.75) over a list of documents."""

    def __init__(self, docs: list[dict], k1: float = 1.5, b: float = 0.75):
        # docs: [{"id", "text", "source"}]
        self.docs = docs
        self.k1, self.b = k1, b
        self.term_freqs = [Counter(tokenize(d["text"])) for d in docs]
        self.lengths = [sum(tf.values()) for tf in self.term_freqs]
        self.avg_len = (sum(self.lengths) / len(docs)) if docs else 0.0
        df = Counter()
        for tf in self.term_freqs:
            df.update(tf.keys())
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def search(self, query: str, limit: int = 15) -> list[dict]:
        terms = tokenize(query)
        scored = []
        for i, tf in enumerate(self.term_freqs):
            score = 0.0
            for t in terms:
                f = tf.get(t)
                if not f:
                    continue
                norm = f + self.k1 * (1 - self.b + self.b * self.lengths[i] / (self.avg_len or 1))
                score += self.idf[t] * f * (self.k1 + 1) / norm
            if score > 0:
                scored.append((score, i))
        scored.sort(reverse=True)
        return [{**self.docs[i], "keyword_score": round(s, 4)} for s, i in scored[:limit]]


_index: BM25Index | None = None
_lock = threading.Lock()


def _load_all_chunks() -> list[dict]:
    from app.config import settings
    from app.services.retrieval.qdrant_service import client

    docs, offset = [], None
    while True:
        points, offset = client.scroll(
            collection_name=settings.QDRANT_COLLECTION,
            limit=256,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        for p in points:
            payload = p.payload or {}
            docs.append({"id": p.id, "text": payload.get("text", ""), "source": payload.get("source", "Unknown")})
        if offset is None:
            return docs


def get_keyword_index() -> BM25Index:
    global _index
    if _index is None:
        with _lock:
            if _index is None:
                with logfire.span("🔤 Building BM25 keyword index"):
                    docs = _load_all_chunks()
                    _index = BM25Index(docs)
                    logfire.info(f"BM25 index built over {len(docs)} chunks")
    return _index


def reset_keyword_index() -> None:
    global _index
    with _lock:
        _index = None


def reciprocal_rank_fusion(ranked_lists: list[list], k: int = 60) -> list[tuple]:
    """
    Combine several ranked lists of ids: score(id) = sum over lists of 1 / (k + rank).
    Robust to the different score scales of vector and BM25 search. Returns [(id, score)] best first.
    """
    scores: dict = {}
    for ranked in ranked_lists:
        for rank, doc_id in enumerate(ranked, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)
