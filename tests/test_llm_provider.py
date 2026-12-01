"""LLM_PROVIDER switch: Groq by default, local Ollama on request."""
from types import SimpleNamespace

import pytest

import app.gateway.client as gw
import app.guardrails.classifier as clf
from app.config import settings
from app.services import metrics


def test_default_provider_is_groq():
    assert settings.LLM_PROVIDER == "groq"
    assert isinstance(gw.make_completions(), gw._FallbackCompletions)


def test_ollama_backend_calls_local_server_and_records_free_tokens(monkeypatch):
    pytest.importorskip("openai")
    monkeypatch.setattr(settings, "LLM_PROVIDER", "ollama")
    monkeypatch.setattr(settings, "OLLAMA_MODEL", "qwen2.5:7b")
    backend = gw.make_completions()
    assert isinstance(backend, gw._OllamaCompletions)

    seen = {}

    def fake_create(model, messages, **kw):
        seen["model"] = model
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="hi"))],
                               usage=SimpleNamespace(prompt_tokens=10, completion_tokens=2))

    monkeypatch.setattr(backend._client.chat.completions, "create", fake_create)
    m = metrics.start_request()
    out = backend.create(messages=[{"role": "user", "content": "x"}], temperature=0)
    summary = metrics.finish_request(m)

    assert out.choices[0].message.content == "hi"
    assert seen["model"] == "qwen2.5:7b"
    assert summary["calls"][0]["model"] == "ollama/qwen2.5:7b"
    assert summary["estimated_cost_usd"] == 0      # local model: no API cost


def test_guard_uses_ollama_model_when_selected(monkeypatch):
    monkeypatch.setattr(settings, "LLM_PROVIDER", "ollama")
    assert clf._guard_model() == settings.OLLAMA_MODEL
    monkeypatch.setattr(settings, "LLM_PROVIDER", "groq")
    assert clf._guard_model() == clf.GUARD_MODEL
