import logfire
from app.agents.state import AgentState
from app.config import settings
from app.services.retrieval.qdrant_service import search_enterprise_knowledge
from app.services.retrieval.ranking_service import rerank_with_scores
from app.services.metrics import stage
from app.services.text_utils import strip_null_chars


def retrieve_node(state: AgentState):
    """
    Vector search (top 15) -> FlashRank rerank (top 5) -> relevance threshold.

    If even the best chunk scores below RERANK_SCORE_THRESHOLD, the question is
    treated as not covered by the documentation and no context is passed on,
    so the responder can answer "not found" instead of guessing.
    """
    query = state["current_query"]
    threshold = settings.RERANK_SCORE_THRESHOLD

    with logfire.span("🔍 Knowledge Retrieval"):
        logfire.info(f"Searching Qdrant for: {query}")
        with stage("search"):  # embedding + Qdrant (+ BM25 if hybrid)
            raw_results = search_enterprise_knowledge(query, limit=15)
        logfire.info(f"Retrieved {len(raw_results)} candidates from Vector DB")

        doc_contents = [doc["content"] for doc in raw_results]

        with stage("rerank"), logfire.span("⚖️ Semantic Reranking"):
            ranked = rerank_with_scores(query, doc_contents, top_n=5)
            logfire.info("Reranking complete. Kept top 5 most relevant chunks.")

        top_score = ranked[0]["score"] if ranked else 0.0

        # score None = reranker failed -> keep the vector-search results rather than dropping everything
        if not ranked or (top_score is not None and top_score < threshold):
            logfire.info(
                f"🚫 Relevance check failed: top score {top_score} < threshold {threshold}. "
                "No context passed to the LLM."
            )
            return {
                "documents": [],
                "status": "No relevant documentation found.",
                "plan": state["plan"] + [f"Relevance check: failed (top score {top_score:.2f} < {threshold})"],
            }

        formatted_docs = [f"CONTENT: {strip_null_chars(d['text'])}" for d in ranked]
        score_label = "n/a" if top_score is None else f"{top_score:.2f}"

    return {
        "documents": formatted_docs,
        "status": "Found technical context.",
        "plan": state["plan"] + [f"Context Retrieved (top score {score_label})"],
    }
