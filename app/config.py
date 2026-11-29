import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class Settings:
    # --- GEMINI EMBEDDINGS ---
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

    # --- VECTOR DB (QDRANT) ---
    QDRANT_URL = os.getenv("QDRANT_CLUSTER_ENDPOINT")
    QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
    QDRANT_COLLECTION = "enterprise_rag"

    # --- RELEVANCE THRESHOLD ---
    # If the best FlashRank score is below this, no context is passed to the LLM
    # and the app answers "not found in the documentation".
    # Baseline (evals/noise_eval.py): answerable min 0.885, unanswerable max 0.182.
    RERANK_SCORE_THRESHOLD = float(os.getenv("RERANK_SCORE_THRESHOLD", "0.5"))

    # --- CONVERSATION MEMORY (Postgres via Neon) ---
    # If set, chat memory is stored in Postgres and survives restarts; otherwise it is kept in RAM.
    NEON_DB_URL = os.getenv("NEON_DB_URL") or None

    @property
    def postgres_uri(self) -> str:
        """Neon URL plus TCP keepalives (serverless Postgres closes idle connections)."""
        base = self.NEON_DB_URL.rstrip("/")
        keepalive = "keepalives=1&keepalives_idle=30&keepalives_interval=10&keepalives_count=5"
        return f"{base}&{keepalive}" if "?" in base else f"{base}?{keepalive}"

    # --- API ACCESS ---
    # If set, /query and /graph require the header  Authorization: Bearer <RAG_API_KEY>.
    # Leave empty for local development (no authentication).
    RAG_API_KEY = os.getenv("RAG_API_KEY") or None

    # --- GUARDRAILS ---
    # Layer 2 (NeMo) costs up to 3 extra Groq calls per question and rarely fires with gpt-oss.
    # Off by default to stay within Groq free-tier limits; set NEMO_LAYER=true in .env to enable.
    NEMO_LAYER = os.getenv("NEMO_LAYER", "false").strip().lower() == "true"

    # --- REASONING ENGINE (GROQ) ---
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")
    GROQ_FALLBACK_API_KEY = os.getenv("GROQ_FALLBACK_API_KEY")

    # Models are set in app/gateway/client.py (gpt-oss-120b, fallback gpt-oss-20b).
    # Portkey is not used: the tutorial gateway was replaced by a direct Groq client.

    
    # --- OBSERVABILITY ---
    LANGSMITH_TRACING = os.getenv("LANGSMITH_TRACING", "true")
    LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY")
    LANGSMITH_PROJECT = os.getenv("LANGSMITH_PROJECT", "rag_scale_test")
    LANGSMITH_ENDPOINT = os.getenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com")

# Apply LangChain environment variables for automatic tracing
os.environ["LANGCHAIN_TRACING_V2"] = os.getenv("LANGSMITH_TRACING", "true")
os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGSMITH_API_KEY", "")
os.environ["LANGCHAIN_PROJECT"] = os.getenv("LANGSMITH_PROJECT", "rag_scale_test")
os.environ["LANGCHAIN_ENDPOINT"] = os.getenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com")

settings = Settings()