"""Small text helpers shared by the API, the agent nodes and ingestion."""


def strip_null_chars(text):
    """Remove NUL characters (\\x00) from a string.

    PostgreSQL cannot store NUL in text or JSONB columns, so a single one in the
    graph state makes the Neon checkpointer fail when it saves the conversation
    ("unsupported Unicode escape sequence"). They can come from PDF extraction
    or, rarely, from LLM output.
    """
    if not text:
        return text
    return text.replace("\x00", "")
