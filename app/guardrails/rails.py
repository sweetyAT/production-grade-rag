import logfire

from app.config import settings
from app.guardrails.colang_rules import COLANG_CONTENT, YAML_CONTENT, RAIL_INDICATORS
from app.guardrails.classifier import classify, canned_reply, ALLOWED_LABEL


_rails = None  # NeMo LLMRails instance, created only if NEMO_LAYER=true


def initialize_rails() -> None:
    """
    Build the NeMo LLMRails instance at app startup — only if NEMO_LAYER=true.
    NeMo is imported here (not at module level) so that, when the layer is off,
    the library is never loaded and the API needs noticeably less memory
    (important on small instances such as Render's free 512 MB tier).
    """
    global _rails

    if not settings.NEMO_LAYER:
        logfire.info("🛡️ NeMo layer disabled (NEMO_LAYER=false) — guardrails use the LLM classifier only.")
        return

    from langchain_groq import ChatGroq
    from nemoguardrails import RailsConfig, LLMRails

    guard_llm = ChatGroq(
        api_key=settings.GROQ_API_KEY,
        model="openai/gpt-oss-20b",
        temperature=0
    )

    config = RailsConfig.from_content(
        colang_content=COLANG_CONTENT,
        yaml_content=YAML_CONTENT
    )

    _rails = LLMRails(config, llm=guard_llm)
    logfire.info("🛡️ NeMo Guardrails initialised (openai/gpt-oss-20b).")
    
    


def guard(message: str) -> tuple[bool, str | None]:
    """
    Two-layer input gate.

    Layer 1: LLM intent classifier (classifier.py) — blocks jailbreaks / attacks and
             off-topic requests, and answers greetings, capability questions and goodbyes.
    Layer 2: NeMo Guardrails (Colang rules) — runs only if layer 1 allowed the message.

    Returns:
        (True,  reply) — a rail fired; return this reply and skip the RAG pipeline.
        (False, None)  — message is clean; proceed to LangGraph.
    """
    with logfire.span("🛡️ Guardrails Check"):
        # --- Layer 1: classifier ---
        label = classify(message)
        logfire.info(f"🏷️ Guard classifier label: {label}")
        if label != ALLOWED_LABEL:
            logfire.info(f"🛡️ Guardrails fired (classifier: {label}) | query='{message[:80]}'")
            return True, canned_reply(label, message)

        # --- Layer 2: NeMo (optional, see NEMO_LAYER in config.py) ---
        if not settings.NEMO_LAYER:
            logfire.info("✅ Guardrails passed (classifier; NeMo layer disabled).")
            return False, None
        if _rails is None:
            logfire.warning("⚠️ NeMo not initialised — skipping layer 2.")
            return False, None

        result = _rails.generate(messages=[{"role": "user", "content": message}])
        content = result.get("content", "") if isinstance(result, dict) else str(result)

        if any(indicator in content for indicator in RAIL_INDICATORS):
            logfire.info(f"🛡️ Guardrails fired (NeMo) | query='{message[:80]}'")
            return True, content

        logfire.info("✅ Guardrails passed (classifier + NeMo).")
        return False, None
