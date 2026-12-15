from langgraph.graph import StateGraph, END
import logfire
from langgraph.checkpoint.memory import MemorySaver
from app.config import settings
from app.agents.state import AgentState
from app.agents.nodes.planner import planner_node
from app.agents.nodes.retriever import retrieve_node
from app.agents.nodes.responder import generate_node


# 1. Initialize the State Graph
workflow = StateGraph(AgentState)


# 2. Define the Nodes
workflow.add_node("planner", planner_node)
workflow.add_node("retriever", retrieve_node)
workflow.add_node("responder", generate_node)

# 3. Define the Edges & Routing Logic
def route_planner(state: AgentState):
    """
    Routes the workflow based on the planner's decision.
    """
    if state["current_query"] in ("CONVERSATIONAL", "OFF_TOPIC"):
        return "responder"
    return "retriever"

workflow.set_entry_point("planner")


# Conditional Edge: Planner -> Router -> (Retriever OR Responder)
workflow.add_conditional_edges(
    "planner",
    route_planner,
    {
        "retriever": "retriever",
        "responder": "responder"
    }
)


workflow.add_edge("retriever", "responder")
workflow.add_edge("responder", END)


# --- MEMORY ---
def create_checkpointer():
    """
    Conversation memory per thread_id (adapted from sourangshupal/8hr-MARATHON).

    NEON_DB_URL set   -> Postgres (Neon): memory survives restarts and works across servers.
    NEON_DB_URL empty -> MemorySaver: memory is kept in RAM and lost on restart.
    If Postgres cannot be reached, the app logs a warning and falls back to MemorySaver.
    """
    if not settings.NEON_DB_URL:
        logfire.info("🧠 NEON_DB_URL not set — using in-memory MemorySaver (lost on restart).")
        return MemorySaver()

    try:
        from langgraph.checkpoint.postgres import PostgresSaver
        from psycopg.rows import dict_row
        from psycopg_pool import ConnectionPool

        # Setup (create tables) on a separate autocommit connection:
        # LangGraph's migrations use CREATE INDEX CONCURRENTLY, which must not run in a transaction.
        with PostgresSaver.from_conn_string(settings.postgres_uri) as setup_saver:
            setup_saver.setup()

        pool = ConnectionPool(
            conninfo=settings.postgres_uri,
            max_size=10,
            open=True,
            timeout=10,
            check=ConnectionPool.check_connection,
            max_idle=240,
            # Required by PostgresSaver (LangGraph docs); prepare_threshold=0 for Neon's pooler
            kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
        )
        logfire.info("🗄️ Postgres checkpointer configured (Neon).")
        return PostgresSaver(pool)
    except Exception as e:
        logfire.warning(f"⚠️ Postgres checkpointer unavailable ({type(e).__name__}: {e}); "
                        "falling back to MemorySaver — memory will be lost on restart.")
        return MemorySaver()


checkpointer = create_checkpointer()


# 4. Compile the Graph with Memory
rag_agent = workflow.compile(checkpointer=checkpointer)

