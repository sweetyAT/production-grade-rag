import logfire
from app.agents.state import AgentState
from app.gateway import llm_client
from app.services.cache import answer_cache, make_key
from app.services.metrics import record_cache_hit, stage
from app.services.text_utils import looks_german, strip_null_chars
from app.services import semantic_cache

NOT_FOUND_ANSWER = (
    "I couldn't find this in the documentation I have access to. "
    "I can answer questions about the indexed Kubernetes and Databricks jobs documentation."
)

OFF_TOPIC_ANSWER = (
    "I can only help with questions about the indexed technical documentation "
    "(Kubernetes and Databricks jobs). Please ask me something about those topics."
)

NOT_FOUND_ANSWER_DE = (
    "Das habe ich in der Dokumentation, auf die ich Zugriff habe, nicht gefunden. "
    "Ich beantworte Fragen zur indexierten Dokumentation über Kubernetes und Databricks Jobs."
)

OFF_TOPIC_ANSWER_DE = (
    "Ich kann nur bei Fragen zur indexierten technischen Dokumentation helfen "
    "(Kubernetes und Databricks Jobs). Bitte stellen Sie mir eine Frage zu diesen Themen."
)

# Conversational mode has no documentation. Without limits the model answered anything
# from its own knowledge (e.g. "order me a pizza" got a list of pizza chains), so this
# prompt keeps it to small talk and questions about the conversation itself.
CONVERSATIONAL_SYSTEM_PROMPT = """You are the conversational part of a technical documentation assistant.
The assistant answers questions about the indexed documentation (Kubernetes and Databricks jobs).
In this mode you have NO documentation.

Rules:
- Greetings, thanks and small talk: reply in one or two short sentences and say that you can help
  with questions about the indexed Kubernetes and Databricks documentation.
- The user sharing information about themselves (name, role, team, e.g. "my name is Alex"):
  acknowledge it in one short sentence (e.g. "Nice to meet you, Alex.") and offer help with the
  documentation. Never say you have no information about something the user just told you.
- Questions about the conversation itself (e.g. the user's name, what was said earlier): answer
  only from the CONVERSATION HISTORY.
- Anything else (general knowledge, advice, or tasks such as ordering food, booking, writing poems
  or e-mails): do not answer it or give partial help. Say briefly that you can only help with
  questions about the indexed Kubernetes and Databricks documentation.
- Never claim abilities you do not have (browsing, ordering, sending messages, analysing files).
- Do not add facts from your own knowledge. No emojis, no tables, no long lists.
- Reply in the language of the LATEST MESSAGE only. Ignore the language of earlier messages:
  an English latest message gets an English reply, a German one a German reply."""


STRICT_SYSTEM_PROMPT = """You are a technical documentation assistant.
Answer the USER QUESTION using ONLY the TECHNICAL CONTEXT you are given.

Rules:
- Every statement in your answer must be supported by the TECHNICAL CONTEXT.
  Do not add facts, commands, flags, numbers or examples from your own knowledge.
- If the context answers only part of the question, answer that part and say
  briefly which part the documentation does not cover.
- If the context does not answer the question at all, reply exactly:
  "The documentation I have access to does not cover this."
- Answer in the language of the USER QUESTION (e.g. German question -> German answer), even though
  the context is in English; keep commands, field names and code unchanged.
- Answer directly: no greeting, no introduction, no emojis, no closing offer. Keep it concise.
  Use short lists or code blocks only when the context contains steps or commands.
- PREVIOUS QUESTIONS are only there to understand follow-up questions; they are not a source of facts."""


def generate_node(state: AgentState):
    """
    Synthesizes a response using both Documentation Context AND Conversation History.
    Uses the Groq client from app/gateway (retries + fallback). Technical answers are cached
    (app/services/cache.py): a repeated question with the same context skips the LLM call.
    """
    query = state["current_query"]

    history_str = ""
    for msg in state["messages"][:-1]:
        role = "User" if msg["role"] == "user" else "Assistant"
        history_str += f"{role}: {msg['content']}\n"

    user_msg = state["messages"][-1]["content"] if state["messages"] else ""

    german = looks_german(user_msg)

    if query == "OFF_TOPIC":
        logfire.info("🚫 Off-topic request — fixed answer (LLM skipped).")
        answer = OFF_TOPIC_ANSWER_DE if german else OFF_TOPIC_ANSWER
        return {
            "final_answer": answer,
            "status": "Outside the documentation topics.",
            "plan": state["plan"] + ["LLM: Skipped (off-topic)"],
            "messages": [{"role": "assistant", "content": answer}],
        }

    if query == "CONVERSATIONAL":
        logfire.info("Generating conversational response using memory.")
        llm_messages = [
            {"role": "system", "content": CONVERSATIONAL_SYSTEM_PROMPT},
            {"role": "user", "content": (
                f"CONVERSATION HISTORY:\n{history_str or '(none)'}\n\n"
                f"LATEST MESSAGE:\n\"{user_msg}\""
            )},
        ]
        cache_key = None  # conversational answers depend on the full history: not cached
    else:
        logfire.info("Generating technical RAG response.")

        # Relevance threshold failed in the retriever -> answer without calling the LLM
        if not state.get("documents"):
            logfire.info("📭 No relevant context — returning not-found answer (LLM skipped).")
            answer = NOT_FOUND_ANSWER_DE if german else NOT_FOUND_ANSWER
            return {
                "final_answer": answer,
                "status": "No relevant documentation found.",
                "plan": state["plan"] + ["LLM: Skipped (no relevant context)"],
                "messages": [{"role": "assistant", "content": answer}],
            }
        # Semantic cache hit in the retriever -> reuse that grounded answer
        if state.get("cached_answer"):
            logfire.info("⚡ Answer served from the semantic cache (LLM call saved).")
            return {
                "final_answer": state["cached_answer"],
                "status": "Semantic cache hit — instant response.",
                "plan": state["plan"],
                "messages": [{"role": "assistant", "content": state["cached_answer"]}],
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
        # Same question + same earlier questions + same retrieved context -> same answer
        cache_key = make_key("answer-v1", STRICT_SYSTEM_PROMPT, previous_questions, user_msg, full_context)

    with stage("responder"), logfire.span("✍️ LLM Synthesis"):
        try:
            cached = answer_cache.get(cache_key) if cache_key else None
            is_cache_hit = cached is not None
            if is_cache_hit:
                content = cached
                record_cache_hit("answer")
            else:
                response = llm_client.chat.completions.create(
                    messages=llm_messages,
                    temperature=0.1,
                    feature="responder",
                )
                content = strip_null_chars(response.choices[0].message.content)
                if cache_key:
                    answer_cache.set(cache_key, content)
                    semantic_cache.remember(query, user_msg, content, state["documents"])

            if is_cache_hit:
                logfire.info("⚡ Cache hit — answer served without an LLM call.")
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