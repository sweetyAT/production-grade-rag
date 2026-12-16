# ============================================================
# CRITICAL: logfire MUST be configured before ALL other imports
# so that spans from all modules are captured from the start.
# ============================================================
import logfire
import os
from dotenv import load_dotenv

load_dotenv()
# Locally, Logfire uses the credentials from `logfire-cli init` (.logfire/).
# On another machine / Docker / cloud, set LOGFIRE_TOKEN (a Logfire write token) in the environment.
logfire.configure(token=os.getenv("LOGFIRE_TOKEN"))

# Now safe to import app modules - logfire is already active
import secrets
from fastapi import Depends, FastAPI, HTTPException, Response, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from app.config import settings
from app.health import router as health_router
from app.agents.graph import rag_agent
from app.agents import memory_admin
from app.guardrails import initialize_rails, guard
from app.guardrails.pii import redact_pii, describe as describe_pii
from app.services.text_utils import strip_null_chars
from app.guardrails import output_rail
from app.services import metrics
from app.services.cache import answer_cache, guard_cache

from pydantic import BaseModel, Field
from typing import Optional


# Initialize FastAPI
app = FastAPI(title="Enterprise Agentic RAG API")
app.include_router(health_router)  # /health and /ready

_security = HTTPBearer(auto_error=False)


def verify_api_key(credentials: HTTPAuthorizationCredentials = Depends(_security)):
    """
    Require a valid bearer token when RAG_API_KEY is configured (adapted from sourangshupal/8hr-MARATHON).
    Without RAG_API_KEY (local development) every request is allowed.
    """
    if not settings.RAG_API_KEY:
        return None
    if not credentials or not secrets.compare_digest(credentials.credentials, settings.RAG_API_KEY):
        logfire.warning("🔒 Unauthorized request: invalid or missing API key.")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return credentials.credentials


@app.on_event("startup")
def startup_event():
    initialize_rails()
    try:
        output_rail.initialize_output_rail()
    except Exception as e:  # the app still works without the output rail
        logfire.error(f"❌ NeMo output rail could not be initialised: {type(e).__name__}: {e}")
    try:
        memory_admin.purge_old_conversations(settings.MEMORY_RETENTION_DAYS)
    except Exception as e:  # never block startup because of the purge
        logfire.warning(f"⚠️ Retention purge failed: {type(e).__name__}: {e}")
    if not settings.RAG_API_KEY:
        logfire.warning("🔓 RAG_API_KEY is not set — /query is open to anyone. Set it before deploying.")

class SearchRequest(BaseModel):
    q: str
    top_k: int = Field(default=5, ge=1, le=10)


class QueryRequest(BaseModel):
    q: str
    thread_id: Optional[str] = "default_user"
    
    
@app.get("/")
def home():
    return {"message": "Enterprise LangGraph RAG API is live."}


@app.get("/graph")
def get_graph_image(_api_key: str = Depends(verify_api_key)):
    """
    Returns the Mermaid image of the agent's workflow.
    """
    try:
        png_bytes = rag_agent.get_graph().draw_mermaid_png()
        return Response(content=png_bytes, media_type="image/png")
    except Exception as e:
        return {"error": f"Could not generate graph image: {e}"}
    
    
@app.post("/search")
def search(request: SearchRequest, _api_key: str = Depends(verify_api_key)):
    """
    Retrieval only (vector search + reranking), no LLM call: returns the best chunks
    with their source document and scores. Used by the MCP server's search_docs tool.
    """
    from app.services.retrieval.search import search_with_sources

    q, _ = redact_pii(strip_null_chars(request.q))
    found = search_with_sources(q, candidates=15, top_n=request.top_k)
    return {"query": q, **found}


@app.delete("/threads/{thread_id}")
def delete_thread(thread_id: str, _api_key: str = Depends(verify_api_key)):
    """
    Right to erasure (GDPR Art. 17): delete the stored conversation memory of one thread.
    The UI calls this from its "Clear History & Memory" button.
    """
    try:
        memory_admin.delete_conversation(thread_id)
    except Exception as e:
        logfire.error(f"❌ Deleting thread failed: {type(e).__name__}: {e}")
        raise HTTPException(status_code=500, detail="Could not delete the conversation")
    return {"deleted": thread_id}


@app.get("/stats")
def get_stats(_api_key: str = Depends(verify_api_key)):
    """Running latency / token / cost totals and cache sizes since the last restart."""
    return {
        **metrics.stats(),
        "cache_enabled": settings.CACHE_ENABLED,
        "cache_entries": {"guard": len(guard_cache), "answer": len(answer_cache)},
    }


@app.post("/query")
def query(request: QueryRequest, _api_key: str = Depends(verify_api_key)):
    """
    Executes the LangGraph RAG flow with memory using a POST request.
    The response includes per-request metrics (latency, LLM calls, tokens, estimated cost, cache hits).
    """
    request_metrics = metrics.start_request()

    # PII redaction: mask e-mails, phone numbers, IBANs, card numbers and API keys before the
    # question reaches the guardrail LLM, the RAG pipeline, the conversation memory or the logs
    q, pii_found = redact_pii(strip_null_chars(request.q))
    pii_steps = [describe_pii(pii_found)] if pii_found else []
    if pii_found:
        logfire.info(f"🔏 {describe_pii(pii_found)}")
    thread_id = request.thread_id

    initial_state = {
        "messages": [{"role": "user", "content": q}],
        "current_query": q,
        "documents": [],
        "cached_answer": None,
        "plan": ["Start"],
        "status": "Initializing Graph..."
    }
    
    # Configuration for Memory (Thread ID)
    config = {"configurable": {"thread_id": thread_id}}
    
    try:
        # Gate 1: Guardrails — LLM classifier (layer 1) + optional NeMo (layer 2), see app/guardrails/rails.py
        with metrics.stage("guardrails"):
            rail_fired, rail_response = guard(q)
        if rail_fired:
            logfire.info(f"🛡️ Request blocked by guardrails | thread={thread_id}")
            summary = metrics.finish_request(request_metrics)
            logfire.info("📊 Request metrics", **{k: v for k, v in summary.items() if k != "calls"})
            return {
                "question": q,
                "answer": rail_response,
                "thought_process": pii_steps + ["Intent: Guardrails Fired", "Retrieval: Skipped",
                                                metrics.describe(summary)],
                "status": "Blocked by guardrails.",
                "sources": [],
                "metrics": summary,
            }

        # Gate 2: LangGraph RAG pipeline
        # Run the graph synchronously to preserve Logfire context variables
        final_output = rag_agent.invoke(initial_state, config=config)

        # Output side 1: NeMo self-check rail (optional, NEMO_OUTPUT_RAIL=true)
        raw_answer = final_output.get("final_answer")
        rail_steps = []
        llm_skipped = any(str(s).startswith("LLM: Skipped") for s in (final_output.get("plan") or []))
        if output_rail.is_active() and not llm_skipped:
            with metrics.stage("output_rail"):
                blocked, raw_answer = output_rail.check_answer(q, raw_answer)
            rail_steps = ["Output rail (NeMo): blocked" if blocked else "Output rail (NeMo): passed"]

        # Output side 2: mask personal data the LLM might repeat or produce
        answer, answer_pii = redact_pii(raw_answer)
        if answer_pii:
            pii_steps = pii_steps + [describe_pii(answer_pii) + " (answer)"]

        summary = metrics.finish_request(request_metrics)
        logfire.info("📊 Request metrics", **{k: v for k, v in summary.items() if k != "calls"})
        return {
            "question": q,
            "answer": answer,
            "metrics": summary,
            "thought_process": pii_steps + (final_output.get("plan") or []) + rail_steps + [metrics.describe(summary)],
            "status": final_output.get("status"),
            "sources": final_output.get("documents", [])
        }
    except Exception as e:
        logfire.error(f"❌ Backend Execution Failed: {e}")
        return {
            "question": q,
            "answer": "I apologize, but I encountered an internal error while processing your request. Please try again later.",
            "thought_process": ["Error encountered during execution.", f"Error type: {type(e).__name__}: {str(e)[:200]}"],
            "status": "error",
            "sources": []
        }