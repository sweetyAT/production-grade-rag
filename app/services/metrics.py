"""
Per-request latency, token and cost metrics.

Each /query call starts a fresh collector (stored in a ContextVar, so concurrent requests do not
mix). Every LLM call records its token usage; /query returns the totals and also adds them to a
running summary served by GET /stats.

Prices are Groq's published on-demand rates in USD per 1M tokens (input, output). Check
https://groq.com/pricing and adjust if they change; the cost is an estimate, the free tier is not billed.
"""
import threading
import time
from contextvars import ContextVar

PRICES_PER_MILLION = {
    "openai/gpt-oss-120b": (0.15, 0.60),
    "openai/gpt-oss-20b": (0.075, 0.30),
}

_current: ContextVar[dict | None] = ContextVar("rag_request_metrics", default=None)


def start_request() -> dict:
    m = {"started": time.perf_counter(), "calls": [], "cache_hits": []}
    _current.set(m)
    return m


def record_llm_call(feature: str, model: str, input_tokens: int | None, output_tokens: int | None) -> None:
    m = _current.get()
    if m is None:
        return
    m["calls"].append({
        "feature": feature,
        "model": model,
        "input_tokens": int(input_tokens or 0),
        "output_tokens": int(output_tokens or 0),
    })


def record_cache_hit(feature: str) -> None:
    m = _current.get()
    if m is not None:
        m["cache_hits"].append(feature)


def _cost(call: dict) -> float:
    price_in, price_out = PRICES_PER_MILLION.get(call["model"], (0.0, 0.0))
    return (call["input_tokens"] * price_in + call["output_tokens"] * price_out) / 1_000_000


def finish_request(m: dict) -> dict:
    """Summary for the API response."""
    calls = m["calls"]
    summary = {
        "latency_ms": round((time.perf_counter() - m["started"]) * 1000),
        "llm_calls": len(calls),
        "input_tokens": sum(c["input_tokens"] for c in calls),
        "output_tokens": sum(c["output_tokens"] for c in calls),
        "estimated_cost_usd": round(sum(_cost(c) for c in calls), 6),
        "cache_hits": list(m["cache_hits"]),
        "calls": calls,
    }
    _totals.add(summary)
    return summary


def describe(summary: dict) -> str:
    """One line for the thought process shown in the UI."""
    line = (f"Metrics: {summary['latency_ms'] / 1000:.1f} s · {summary['llm_calls']} LLM calls · "
            f"{summary['input_tokens'] + summary['output_tokens']:,} tokens · "
            f"~${summary['estimated_cost_usd']:.5f}")
    if summary["cache_hits"]:
        line += " · cache: " + ", ".join(summary["cache_hits"])
    return line


class _Totals:
    """Running totals since the last restart (GET /stats)."""

    def __init__(self):
        self._lock = threading.Lock()
        self.reset()

    def reset(self):
        self.requests = 0
        self.latency_ms_sum = 0
        self.llm_calls = 0
        self.tokens = 0
        self.cost = 0.0
        self.requests_with_cache_hit = 0

    def add(self, s: dict):
        with self._lock:
            self.requests += 1
            self.latency_ms_sum += s["latency_ms"]
            self.llm_calls += s["llm_calls"]
            self.tokens += s["input_tokens"] + s["output_tokens"]
            self.cost += s["estimated_cost_usd"]
            self.requests_with_cache_hit += 1 if s["cache_hits"] else 0

    def snapshot(self) -> dict:
        with self._lock:
            n = self.requests or 1
            return {
                "requests": self.requests,
                "avg_latency_ms": round(self.latency_ms_sum / n) if self.requests else 0,
                "llm_calls": self.llm_calls,
                "total_tokens": self.tokens,
                "estimated_cost_usd": round(self.cost, 6),
                "requests_with_cache_hit": self.requests_with_cache_hit,
            }


_totals = _Totals()


def stats() -> dict:
    return _totals.snapshot()
