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

PRIMARY_MODEL = "openai/gpt-oss-120b"
FALLBACK_MODEL = "openai/gpt-oss-20b"

_PRIMARY_KEY = settings.GROQ_API_KEY
_FALLBACK_KEY = settings.GROQ_FALLBACK_API_KEY or settings.GROQ_API_KEY


class _FallbackCompletions:
    """Mimics client.chat.completions with a primary -> fallback strategy."""

    def __init__(self):
        self._primary = Groq(api_key=_PRIMARY_KEY, max_retries=2)
        self._fallback = Groq(api_key=_FALLBACK_KEY, max_retries=2)

    def create(self, messages, **kwargs):
        kwargs.pop("model", None)  # the model is chosen here, not by the caller
        try:
            return self._primary.chat.completions.create(
                model=PRIMARY_MODEL, messages=messages, **kwargs
            )
        except Exception as e:
            logfire.warning(f"Primary model failed ({e}). Falling back to {FALLBACK_MODEL}.")
            return self._fallback.chat.completions.create(
                model=FALLBACK_MODEL, messages=messages, **kwargs
            )


class _Chat:
    def __init__(self):
        self.completions = _FallbackCompletions()


class _GatewayClient:
    def __init__(self):
        self.chat = _Chat()


# Kept the old name so responder.py does not need to change
portkey_client = _GatewayClient()


def get_langchain_llm(feature: str = "rag"):
    """LangChain LLM with retries and a gpt-oss-120b -> gpt-oss-20b fallback (used by planner.py)."""
    primary = ChatGroq(api_key=_PRIMARY_KEY, model=PRIMARY_MODEL, temperature=0, max_retries=2)
    fallback = ChatGroq(api_key=_FALLBACK_KEY, model=FALLBACK_MODEL, temperature=0, max_retries=2)
    return primary.with_fallbacks([fallback])


def extract_cache_status(response) -> str:
    """No gateway cache without Portkey, so every response is a cache miss."""
    return "MISS"