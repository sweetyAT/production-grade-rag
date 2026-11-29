"""
/health — liveness: the process is running.
/ready  — readiness: Qdrant is reachable, the collection exists, and the required keys are set.
          Deliberately makes NO LLM call, so cloud health checks never use Groq tokens.
"""
import logfire
from fastapi import APIRouter
from fastapi.responses import JSONResponse

from app.config import settings

router = APIRouter(tags=["health"])


@router.get("/health")
def health():
    """Liveness probe: returns 200 if the process is running."""
    return {"status": "ok"}


@router.get("/ready")
def ready():
    """Readiness probe: 200 only if the app's external dependencies are usable."""
    checks = {}

    try:
        from app.services.retrieval.qdrant_service import client
        checks["qdrant"] = "ok" if client.collection_exists(settings.QDRANT_COLLECTION) else "collection missing"
    except Exception as e:
        checks["qdrant"] = f"error: {type(e).__name__}"

    checks["groq_key"] = "ok" if settings.GROQ_API_KEY else "missing"
    checks["gemini_key"] = "ok" if settings.GEMINI_API_KEY else "missing"

    healthy = all(v == "ok" for v in checks.values())
    if not healthy:
        logfire.warning("Readiness check failed", checks=checks)
    return JSONResponse(
        status_code=200 if healthy else 503,
        content={"status": "ready" if healthy else "not_ready", "checks": checks},
    )
