"""
MCP server for the Enterprise RAG API.

Exposes the documentation assistant as tools for any MCP client
(e.g. Claude Desktop, Cursor, VS Code):

    search_docs(query, top_k)   -> best matching document chunks with sources and scores (no LLM call)
    ask_docs(question, thread)  -> full RAG answer (guardrails, retrieval, reranking, generation)
    api_status()                -> readiness of the API and its dependencies

The server is a thin HTTP client of the FastAPI backend, so it works with the local
backend or the deployed one. Configuration (environment variables):

    RAG_API_URL   default http://127.0.0.1:8000
    RAG_API_KEY   bearer token, required if the API has RAG_API_KEY set

Run (stdio transport, as MCP clients expect):
    python -m mcp_server.server
"""
import logging
import os

import httpx
from mcp.server.mcpserver import MCPServer  # MCP Python SDK v2

API_URL = os.getenv("RAG_API_URL", "http://127.0.0.1:8000").rstrip("/")
API_KEY = os.getenv("RAG_API_KEY", "")
# The free deployment sleeps when idle; the first request can take about a minute.
TIMEOUT = httpx.Timeout(150.0, connect=30.0)

logging.getLogger("httpx").setLevel(logging.WARNING)  # keep request logs out of the client's log

mcp = MCPServer(
    "enterprise-rag-docs",
    instructions=(
        "Tools for an enterprise documentation assistant (Kubernetes, Databricks jobs, enterprise IT). "
        "Use search_docs to find and quote passages with their sources; use ask_docs for a generated answer."
    ),
)


def _headers() -> dict:
    return {"Authorization": f"Bearer {API_KEY}"} if API_KEY else {}


def _post(path: str, payload: dict) -> dict:
    with httpx.Client(timeout=TIMEOUT) as client:
        response = client.post(f"{API_URL}{path}", json=payload, headers=_headers())
    if response.status_code == 401:
        raise RuntimeError("The RAG API rejected the request (401): set RAG_API_KEY for the MCP server.")
    response.raise_for_status()
    return response.json()


@mcp.tool()
def search_docs(query: str, top_k: int = 5) -> str:
    """
    Search the indexed Kubernetes, Databricks and enterprise IT documentation.
    Returns the most relevant passages with their source file and relevance score,
    without generating an answer. Use this to find and quote documentation.

    Args:
        query: what to search for, in natural language
        top_k: number of passages to return (1-10)
    """
    data = _post("/search", {"q": query, "top_k": max(1, min(int(top_k), 10))})
    results = data.get("results", [])
    if not results:
        return "No passages found."

    lines = []
    if not data.get("relevant", True):
        lines.append(
            f"Note: the best passage scored {data.get('top_score')}, below the relevance threshold; "
            "the documentation probably does not cover this question.\n"
        )
    for i, r in enumerate(results, 1):
        lines.append(f"[{i}] source: {r.get('source')} | relevance: {r.get('rerank_score')}\n{r.get('text', '').strip()}\n")
    return "\n".join(lines)


@mcp.tool()
def ask_docs(question: str, thread_id: str = "mcp-session") -> str:
    """
    Ask the documentation assistant a question and get a full answer generated
    from the indexed documents. Unsafe or off-topic questions are refused, and
    questions the documents do not cover are answered with "not found".

    Args:
        question: the question in natural language
        thread_id: conversation id; reuse it for follow-up questions
    """
    data = _post("/query", {"q": question, "thread_id": thread_id})
    answer = data.get("answer") or "(no answer)"
    steps = " -> ".join(data.get("thought_process") or [])
    return f"{answer}\n\n---\nSteps: {steps}" if steps else answer


@mcp.tool()
def api_status() -> str:
    """Check whether the RAG API and its dependencies (vector database, LLM and embedding keys) are ready."""
    with httpx.Client(timeout=TIMEOUT) as client:
        response = client.get(f"{API_URL}/ready")
    return f"HTTP {response.status_code}: {response.text}"


if __name__ == "__main__":
    mcp.run()  # stdio transport
