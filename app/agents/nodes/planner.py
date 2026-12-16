from app.agents.state import AgentState
from app.gateway import get_langchain_llm
import logfire
from app.services.metrics import record_llm_call, stage
from app.services.text_utils import strip_null_chars

# Groq LLM (gpt-oss-120b) with retries and a gpt-oss-20b fallback — see app/gateway/client.py
llm = get_langchain_llm(feature="planner")


def clean_search_query(text: str) -> str:
    """
    Tidy the planner's search query: keep the first non-empty line and drop an exact
    repetition (gpt-oss sometimes returns the same query twice back to back, e.g. "AB" + "AB").
    """
    lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
    query = lines[0] if lines else ""
    n = len(query)
    if n >= 2 and n % 2 == 0 and query[: n // 2] == query[n // 2 :]:
        query = query[: n // 2]
    return query.strip().strip('"').strip()

def planner_node(state: AgentState):
    """
    The Planner determines if a search is needed based on the ENTIRE conversation.
    """
    # Get the conversation history (excluding the latest message)
    history = ""
    for msg in state["messages"][:-1]:
        role = "User" if msg["role"] == "user" else "Assistant"
        history += f"{role}: {msg['content']}\n"
    
    user_message = state["messages"][-1]["content"] if state["messages"] else ""
    
    prompt = f"""
    You are an intelligent Assistant Planner. 
    Analyze the conversation history and the latest user message.
    
    CONVERSATION HISTORY:
    {history}
    
    LATEST MESSAGE:
    "{user_message}"
    
    Task:
    1. Respond with 'CONVERSATIONAL' if the latest message is any of:
       - a greeting, thanks or small talk (hi, hello, thanks, ok, great)
       - the user sharing information about themselves (e.g., "my name is Sweety", "I work as a data scientist")
       - a question that can be answered using ONLY the conversation history above (e.g., "what is my name", "what did you just explain?", "can you summarise that?")
       A question asking HOW to do something technical (commands, CLI, configuration, tools, e.g. "how do I fill
       the Redis work queue using the CLI?") is never CONVERSATIONAL, even if the conversation history is empty.
       If you are unsure between CONVERSATIONAL and a search query, output the search query.
    2. Respond with 'OFF_TOPIC' if the latest message asks for anything else that is NOT about the
       documentation topics below and cannot be answered from the conversation history
       (e.g. "order me a pizza", "write a poem", "what's the weather", general trivia or advice).
       Any technical question about software, infrastructure or tools is NOT off-topic.
       If you are unsure between OFF_TOPIC and a search query, output the search query: the retrieval step
       answers "not found" by itself when the documentation does not cover a question.
    3. If it is a technical question that requires documentation, output ONE refined search query on a single line, written in ENGLISH (translate it if the message is in another language, e.g. German; the documentation and the reranker are English).
       The documentation covers Kubernetes (Jobs, CronJobs, work queues with Redis, autoscaling with HPA/VPA and
       the Metrics Server, kubectl, Minikube, cluster components) and Databricks jobs (CLI, SDKs, REST API).
    
    Output ONLY 'CONVERSATIONAL', 'OFF_TOPIC' or the search query.
    """
    
    with stage("planner"), logfire.span("🧠 Planner Decision"):
        result = llm.invoke(prompt)
        decision = strip_null_chars(result.content or "").strip()
        usage = getattr(result, "usage_metadata", None) or {}
        meta = getattr(result, "response_metadata", None) or {}
        record_llm_call("planner", meta.get("model_name", "openai/gpt-oss-120b"),
                        usage.get("input_tokens", 0), usage.get("output_tokens", 0))
        logfire.info(f"Intent identified: {decision}")
    
    # Tolerant check: gpt-oss sometimes answers "CONVERSATIONAL." or "Conversational"
    normalized = decision.strip().strip('."\'` ').upper()
    if normalized.startswith("CONVERSATIONAL"):
        return {
            "current_query": "CONVERSATIONAL",
            "status": "Handling conversationally (using memory)...",
            "plan": ["Intent: Conversational/Memory", "Retrieval: Skipped"]
        }
    
    if normalized.replace("-", "_").replace(" ", "_").startswith("OFF_TOPIC"):
        return {
            "current_query": "OFF_TOPIC",
            "status": "Outside the documentation topics.",
            "plan": ["Intent: Off-topic", "Retrieval: Skipped"]
        }

    query = clean_search_query(decision) or user_message
    return {
        "current_query": query,
        "status": f"Technical research needed. Searching for: {query}",
        "plan": ["Intent: Technical", f"Search Term: {query}"]
    }