"""
Small in-memory answer cache (TTL + size limit, thread-safe).

Used for the two LLM calls whose result depends only on their input:
  - the guardrail classifier (same message -> same label)
  - the responder (same question + same previous questions + same retrieved context -> same answer)

Repeated questions are then answered without a Groq call, which saves latency and free-tier quota.
In memory on purpose: no extra service, and it is emptied on every restart/deploy, so answers
from older code or an older prompt are never served. Switch off with CACHE_ENABLED=false
(e.g. for evaluation runs that must call the LLM every time).
"""
import hashlib
import threading
import time
from collections import OrderedDict

from app.config import settings


class TTLCache:
    def __init__(self, max_entries: int, ttl_seconds: float):
        self.max_entries = max_entries
        self.ttl = ttl_seconds
        self._data: OrderedDict[str, tuple[float, object]] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def get(self, key: str):
        if not settings.CACHE_ENABLED:
            return None
        with self._lock:
            item = self._data.get(key)
            if item is None or item[0] <= time.time():
                if item is not None:
                    del self._data[key]
                self.misses += 1
                return None
            self._data.move_to_end(key)
            self.hits += 1
            return item[1]

    def set(self, key: str, value) -> None:
        if not settings.CACHE_ENABLED or value is None:
            return
        with self._lock:
            self._data[key] = (time.time() + self.ttl, value)
            self._data.move_to_end(key)
            while len(self._data) > self.max_entries:
                self._data.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()
            self.hits = self.misses = 0

    def __len__(self) -> int:
        return len(self._data)


def make_key(*parts: str) -> str:
    """Stable key from text parts; whitespace and case of the parts are normalised."""
    normalised = "\x1f".join(" ".join((p or "").split()).lower() for p in parts)
    return hashlib.sha256(normalised.encode("utf-8")).hexdigest()


guard_cache = TTLCache(settings.CACHE_MAX_ENTRIES, settings.CACHE_TTL_SECONDS)
answer_cache = TTLCache(settings.CACHE_MAX_ENTRIES, settings.CACHE_TTL_SECONDS)
