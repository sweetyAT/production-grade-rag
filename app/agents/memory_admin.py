"""
GDPR helpers for conversation memory (right to erasure, storage limitation).

- delete_conversation(thread_id): removes every stored checkpoint of one conversation
  (Postgres/Neon or in-memory). Used by DELETE /threads/{thread_id} and the UI's
  "Clear History & Memory" button.
- purge_old_conversations(days): deletes conversations whose last message is older than
  MEMORY_RETENTION_DAYS. Runs at API startup (Render's free tier restarts the API after every
  idle period, so this runs regularly). In-memory memory is lost on restart anyway.
"""
import logfire

from app.agents.graph import checkpointer

_OLD_THREADS_SQL = """
    SELECT thread_id
    FROM checkpoints
    GROUP BY thread_id
    HAVING max((checkpoint ->> 'ts')::timestamptz) < now() - make_interval(days => %s)
"""


def delete_conversation(thread_id: str) -> None:
    checkpointer.delete_thread(thread_id)
    logfire.info("🗑️ Conversation deleted (right to erasure)", thread_id=thread_id)


def purge_old_conversations(days: int) -> int:
    """Delete conversations older than `days`; returns how many were deleted (0 if not Postgres)."""
    if days <= 0:
        return 0
    pool = getattr(checkpointer, "conn", None)
    if pool is None or not hasattr(pool, "connection"):
        return 0  # MemorySaver: nothing persistent to purge

    with pool.connection() as conn:
        rows = conn.execute(_OLD_THREADS_SQL, (days,)).fetchall()
    thread_ids = [r["thread_id"] if isinstance(r, dict) else r[0] for r in rows]
    for thread_id in thread_ids:
        checkpointer.delete_thread(thread_id)
    logfire.info(f"🧹 Retention purge: deleted {len(thread_ids)} conversations older than {days} days")
    return len(thread_ids)
