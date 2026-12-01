"""
LLM gateway (direct Groq version, no Portkey).

Same public names as the Portkey version, so planner.py and responder.py
work unchanged:
  - portkey_client.chat.completions.create(messages=..., temperature=...)
  - get_langchain_llm(feature=...)
  - extract_cache_status(response)

Reliability features kept: automatic retries (Groq SDK) and a fallback
from gpt-oss-120b (primary key) to gpt-oss-20b (fallback key) when the primary call fails.
"""
import logfire
from groq import Groq
from langchain_groq import ChatGroq

from app.config import settings
from app.services.metrics import record_llm_call

PRIMARY_MODEL = "openai/gpt-oss-120b"
FALLBACK_MODEL = "openai/gpt-oss-20b"

_PRIMARY_KEY = settings.GROQ_API_KEY
_FALLBACK_KEY = settings.GROQ_FALLBACK_API_KEY or settings.GROQ_API_KEY


class _FallbackCompletions:
    """Mimics client.chat.completions with a primary -> fallback strategy."""

    def __init__(self):
        self._primary = Groq(api_key=_PRIMARY_KEY, max_retries=2)
        self._fallback = Groq(api_key=_FALLBACK_KEY, max_retries=2)

    def create(self, messages, feature: str = "responder", **kwargs):
        kwargs.pop("model", None)  # the model is chosen here, not by the caller
        try:
            response = self._primary.chat.completions.create(
                model=PRIMARY_MODEL, messages=messages, **kwargs
            )
            model = PRIMARY_MODEL
        except Exception as e:
            logfire.warning(f"Primary model failed ({e}). Falling back to {FALLBACK_MODEL}.")
            response = self._fallback.chat.completions.create(
                model=FALLBACK_MODEL, messages=messages, **kwargs
            )
            model = FALLBACK_MODEL
        usage = getattr(response, "usage", None)
        record_llm_call(feature, model,
                        getattr(usage, "prompt_tokens", 0), getattr(usage, "completion_tokens", 0))
        return response


class _OllamaCompletions:
    """Same interface, backed by a local Ollama server (OpenAI-compatible API). No fallback model."""

    def __init__(self):
        from openai import OpenAI  # imported only when Ollama is used

        self._client = OpenAI(base_url=settings.OLLAMA_BASE_URL, api_key="ollama")
        self.model = settings.OLLAMA_MODEL

    def create(self, messages, feature: str = "responder", **kwargs):
        kwargs.pop("model", None)
        response = self._client.chat.completions.create(model=self.model, messages=messages, **kwargs)
        usage = getattr(response, "usage", None)
        record_llm_call(feature, f"ollama/{self.model}",
                        getattr(usage, "prompt_tokens", 0), getattr(usage, "completion_tokens", 0))
        return response


def make_completions():
    """Completions backend for the configured LLM_PROVIDER."""
    if settings.LLM_PROVIDER == "ollama":
        logfire.info(f"🏠 LLM provider: local Ollama ({settings.OLLAMA_MODEL} at {settings.OLLAMA_BASE_URL})")
        return _OllamaCompletions()
    return _FallbackCompletions()


class _Chat:
    def __init__(self):
        self.completions = make_completions()


class _GatewayClient:
    def __init__(self):
        self.chat = _Chat()


# Kept the old name so responder.py does not need to change
portkey_client = _GatewayClient()


def get_langchain_llm(feature: str = "rag"):
    """LangChain LLM with retries and a gpt-oss-120b -> gpt-oss-20b fallback (used by planner.py)."""
    if settings.LLM_PROVIDER == "ollama":
        from langchain_openai import ChatOpenAI  # imported only when Ollama is used

        return ChatOpenAI(base_url=settings.OLLAMA_BASE_URL, api_key="ollama",
                          model=settings.OLLAMA_MODEL, temperature=0, max_retries=2)
    primary = ChatGroq(api_key=_PRIMARY_KEY, model=PRIMARY_MODEL, temperature=0, max_retries=2)
    fallback = ChatGroq(api_key=_FALLBACK_KEY, model=FALLBACK_MODEL, temperature=0, max_retries=2)
    return primary.with_fallbacks([fallback])


def extract_cache_status(response) -> str:
    """No gateway cache without Portkey, so every response is a cache miss."""
    return "MISS"