import logfire
from app.agents.state import AgentState
from app.gateway import portkey_client, extract_cache_status

NOT_FOUND_ANSWER = (
    "I couldn't find this in the documentation I have access to. "
    "I can answer questions about the indexed Kubernetes and enterprise IT documents."
)


STRICT_SYSTEM_PROMPT = """You are a technical documentation assistant.
Answer the USER QUESTION using ONLY the TECHNICAL CONTEXT you are given.

Rules:
- Every statement in your answer must be supported by the TECHNICAL CONTEXT.
  Do not add facts, commands, flags, numbers or examples from your own knowledge.
- If the context answers only part of the question, answer that part and say
  briefly which part the documentation does not cover.
- If the context does not answer the question at all, reply exactly:
  "The documentation I have access to does not cover this."
- Answer directly: no greeting, no introduction, no emojis, no closing offer. Keep it concise.
  Use short lists or code blocks only when the context contains steps or commands.
- PREVIOUS QUESTIONS are only there to understand follow-up questions; they are not a source of facts."""


def generate_node(state: AgentState):
    """
    Synthesizes a response using both Documentation Context AND Conversation History.
    Uses the native Portkey client (not LangChain) so we can read the
    x-portkey-cache-status response header and surface Cache: Hit in the UI.
    """
    query = state["current_query"]

    history_str = ""
    for msg in state["messages"][:-1]:
        role = "User" if msg["role"] == "user" else "Assistant"
        history_str += f"{role}: {msg['content']}\n"

    user_msg = state["messages"][-1]["content"] if state["messages"] else ""

    if query == "CONVERSATIONAL":
        logfire.info("Generating conversational response using memory.")
        prompt = f"""
        You are a friendly and helpful Enterprise AI Assistant.
        Answer the user's latest message using the CONVERSATION HISTORY below.

        CONVERSATION HISTORY:
        {history_str}

        LATEST MESSAGE:
        "{user_msg}"
        """
        llm_messages = [{"role": "user", "content": prompt}]
    else:
        logfire.info("Generating technical RAG response.")

        # Relevance threshold failed in the retriever -> answer without calling the LLM
        if not state.get("documents"):
            logfire.info("📭 No relevant context — returning not-found answer (LLM skipped).")
            return {
                "final_answer": NOT_FOUND_ANSWER,
                "status": "No relevant documentation found.",
                "plan": state["plan"] + ["LLM: Skipped (no relevant context)"],
                "messages": [{"role": "assistant", "content": NOT_FOUND_ANSWER}],
            }
        max_context_chars = 25000
        full_context = ""

        for doc in state["documents"]:
            if len(full_context) + len(doc) < max_context_chars:
                full_context += doc + "\n\n"
            else:
                logfire.warning("Context truncated to fit Groq TPM limits.")
                break

        # Only the user's earlier QUESTIONS are passed as history: enough to resolve follow-ups
        # ("and for Jobs?"), but old (possibly long, pre-strict-prompt) answers can no longer
        # set the style or act as an extra, unchecked source of facts.
        previous_questions = "\n".join(
            f"- {m['content']}" for m in state["messages"][:-1] if m["role"] == "user"
        ) or "(none)"

        llm_messages = [
            {"role": "system", "content": STRICT_SYSTEM_PROMPT},
            {"role": "user", "content": (
                f"TECHNICAL CONTEXT:\n{full_context}\n"
                f"PREVIOUS QUESTIONS IN THIS CONVERSATION:\n{previous_questions}\n\n"
                f"USER QUESTION:\n\"{user_msg}\""
            )},
        ]

    with logfire.span("✍️ LLM Synthesis"):
        try:
            response = portkey_client.chat.completions.create(
                messages=llm_messages,
                temperature=0.1
            )
            content = response.choices[0].message.content
            cache_status = extract_cache_status(response)
            is_cache_hit = cache_status == "HIT"

            if is_cache_hit:
                logfire.info("⚡ Gateway Cache Hit — response served from Portkey cache.")
                plan_update = state["plan"] + ["Cache: Hit ⚡"]
                status = "Cache hit — instant response."
            else:
                logfire.info("✅ Response synthesised via LLM.")
                plan_update = state["plan"]
                status = "Response generated."

            return {
                "final_answer": content,
                "status": status,
                "plan": plan_update,
                "messages": [{"role": "assistant", "content": content}]
            }

        except Exception as e:
            logfire.error(f"LLM Generation failed: {e}")
            raise e