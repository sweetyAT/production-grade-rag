"""
Per-request latency, token and cost metrics.

Each /query call starts a fresh collector (stored in a ContextVar, so concurrent requests do not
mix). It measures the total server-side latency (time.perf_counter from request start to response)
and, per pipeline stage, how long that stage took (guardrails, planner, search, rerank, responder,
output_rail). Every LLM call records its token usage. /query returns the summary; GET /stats keeps
running totals since the last restart, including latency percentiles (p50, p95) and average stage times.

Not included: network time to the client, UI rendering and Render's cold start.

Prices are Groq's published on-demand rates in USD per 1M tokens (input, output). Check
https://groq.com/pricing and adjust if they change; the cost is an estimate, the free tier is not billed.
"""
import math
import threading
import time
from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar

PRICES_PER_MILLION = {
    "openai/gpt-oss-120b": (0.15, 0.60),
    "openai/gpt-oss-20b": (0.075, 0.30),
}

_current: ContextVar[dict | None] = ContextVar("rag_request_metrics", default=None)


def start_request() -> dict:
    m = {"started": time.perf_counter(), "calls": [], "cache_hits": [], "stages": {}}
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


@contextmanager
def stage(name: str):
    """Time one pipeline stage: `with stage("planner"): ...` (no-op outside a request)."""
    m = _current.get()
    started = time.perf_counter()
    try:
        yield
    finally:
        if m is not None:
            elapsed = (time.perf_counter() - started) * 1000
            m["stages"][name] = m["stages"].get(name, 0.0) + elapsed  # rounded only in the summary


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
        "stages_ms": {k: round(v) for k, v in m["stages"].items()},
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
        self.latencies = deque(maxlen=1000)   # last 1000 requests, for percentiles
        self.stage_sums: dict[str, float] = {}
        self.stage_counts: dict[str, int] = {}
        self.requests = 0
        self.latency_ms_sum = 0
        self.llm_calls = 0
        self.tokens = 0
        self.cost = 0.0
        self.requests_with_cache_hit = 0

    def add(self, s: dict):
        with self._lock:
            self.requests += 1
            self.latencies.append(s["latency_ms"])
            for name, ms in s.get("stages_ms", {}).items():
                self.stage_sums[name] = self.stage_sums.get(name, 0) + ms
                self.stage_counts[name] = self.stage_counts.get(name, 0) + 1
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
                "p50_latency_ms": percentile(self.latencies, 50),
                "p95_latency_ms": percentile(self.latencies, 95),
                "avg_stage_ms": {k: round(self.stage_sums[k] / self.stage_counts[k]) for k in self.stage_sums},
                "llm_calls": self.llm_calls,
                "total_tokens": self.tokens,
                "estimated_cost_usd": round(self.cost, 6),
                "requests_with_cache_hit": self.requests_with_cache_hit,
            }


def percentile(values, p: float) -> int:
    """Nearest-rank percentile (0 if there are no values)."""
    data = sorted(values)
    if not data:
        return 0
    rank = max(1, math.ceil(p / 100 * len(data)))
    return int(data[rank - 1])


_totals = _Totals()


def stats() -> dict:
    return _totals.snapshot()
