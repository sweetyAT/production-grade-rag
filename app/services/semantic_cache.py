"""
Semantic answer cache: questions with the same meaning but different wording reuse an answer.

How it works
  - Key: the planner's search query (standalone and in English, so follow-ups are already
    resolved and German questions are translated), embedded with the same model as retrieval.
  - Lookup: cosine similarity against cached queries; a hit needs >= SEMANTIC_CACHE_THRESHOLD.
  - Answers are kept per language (en/de), so a German question never gets an English answer.
  - Only grounded technical answers are stored (no refusals, no "not covered" replies).
  - In memory, with the same TTL and size limit as the exact-match cache; emptied on restart.

Off by default (SEMANTIC_CACHE_ENABLED=false). A false hit returns a confident answer to a
different question. evals/semantic_cache_eval.py (16 Dec 2026) found no safe threshold with Gemini
embeddings: "Horizontal Pod Autoscaler" vs. "Vertical Pod Autoscaler" scored 0.934, above every
rephrasing (0.877-0.932). See DOCS/evaluation.md#semantic-cache.
Also off whenever CACHE_ENABLED=false (tests, evaluation runs).

The query embedding is memoised in embedding.embed_query, so the cache check and the vector
search share one embedding call.
"""
import threading
import time

import logfire
import numpy as np

from app.config import settings
from app.services.retrieval.embedding import embed_query
from app.services.text_utils import looks_german

NOT_COVERED_PREFIX = "The documentation I have access to does not cover"


def is_enabled() -> bool:
    return settings.SEMANTIC_CACHE_ENABLED and settings.CACHE_ENABLED


def language_of(message: str) -> str:
    return "de" if looks_german(message) else "en"


class SemanticCache:
    def __init__(self, max_entries: int, ttl_seconds: float):
        self.max_entries = max_entries
        self.ttl = ttl_seconds
        self._entries: list[dict] = []
        self._lock = threading.Lock()

    @staticmethod
    def _unit(vector) -> np.ndarray:
        v = np.asarray(vector, dtype=np.float32)
        norm = float(np.linalg.norm(v))
        return v / norm if norm else v

    def lookup(self, vector, lang: str, threshold: float):
        """Return (entry, similarity) for the best match at or above the threshold, else (None, best)."""
        q = self._unit(vector)
        now = time.time()
        best, best_sim = None, 0.0
        with self._lock:
            self._entries = [e for e in self._entries if e["expires"] > now]
            for e in self._entries:
                if e["lang"] != lang or e["vector"].shape != q.shape:
                    continue
                sim = float(np.dot(q, e["vector"]))
                if sim > best_sim:
                    best, best_sim = e, sim
        if best is not None and best_sim >= threshold:
            return best, best_sim
        return None, best_sim

    def store(self, vector, query: str, lang: str, answer: str, documents: list[str]) -> None:
        with self._lock:
            self._entries.append({
                "vector": self._unit(vector), "query": query, "lang": lang,
                "answer": answer, "documents": list(documents),
                "expires": time.time() + self.ttl,
            })
            if len(self._entries) > self.max_entries:
                self._entries = self._entries[-self.max_entries:]

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def __len__(self) -> int:
        return len(self._entries)


semantic_cache = SemanticCache(settings.CACHE_MAX_ENTRIES, settings.CACHE_TTL_SECONDS)


def check(query: str, user_message: str):
    """Return (entry, similarity) on a hit, (None, best_similarity) on a miss, (None, None) if off or failed."""
    if not is_enabled():
        return None, None
    try:
        vector = embed_query(query)
    except Exception as e:  # embedding unavailable -> behave as a miss
        logfire.warning(f"Semantic cache check skipped ({type(e).__name__}: {str(e)[:120]})")
        return None, None
    return semantic_cache.lookup(vector, language_of(user_message), settings.SEMANTIC_CACHE_THRESHOLD)


def remember(query: str, user_message: str, answer: str, documents: list[str]) -> None:
    """Store a grounded technical answer. Refusals and "not covered" replies are not cached."""
    if not is_enabled() or not answer or answer.startswith(NOT_COVERED_PREFIX):
        return
    try:
        vector = embed_query(query)  # memoised: no extra embedding call
    except Exception:
        return
    semantic_cache.store(vector, query, language_of(user_message), answer, documents)
