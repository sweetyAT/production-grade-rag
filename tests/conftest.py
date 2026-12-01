"""
Test setup: dummy configuration so the app can be imported without real keys,
network access or a database. Must run before any `app` import.
Every external service (Groq, Qdrant, Neon, Logfire) is mocked in the tests.
"""
import os

os.environ.update({
    "GROQ_API_KEY": "test-key",
    "GROQ_FALLBACK_API_KEY": "test-key",
    "GEMINI_API_KEY": "test-key",
    "QDRANT_CLUSTER_ENDPOINT": "http://localhost:6333",
    "QDRANT_API_KEY": "",
    "NEON_DB_URL": "",            # -> in-memory checkpointer, no database connection
    "RAG_API_KEY": "",            # auth off by default; individual tests switch it on
    "NEMO_LAYER": "false",
    "CACHE_ENABLED": "false",     # caching is tested explicitly in test_cache_metrics.py
    "LOGFIRE_TOKEN": "",
    "LOGFIRE_SEND_TO_LOGFIRE": "false",
    "LANGSMITH_TRACING": "false",
})
