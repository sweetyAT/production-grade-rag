"""Small text helpers shared by the API, the agent nodes and ingestion."""
import re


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


# Common German words that are not also everyday English words ("die", "was", "an" are left out)
_GERMAN_WORDS = {
    "ich", "du", "wir", "sie", "ist", "sind", "habe", "hast", "hat", "nicht", "und", "oder",
    "der", "das", "den", "dem", "ein", "eine", "einen", "wie", "warum", "wieso", "wer", "welche",
    "kann", "kannst", "mir", "mich", "mein", "meine", "bitte", "danke", "hallo", "guten", "tschuess",
    "auf", "zu", "auch", "noch", "gibt", "ja", "nein", "witz", "hilfe",
}


def looks_german(text):
    """Rough check whether a message is German, used to pick the language of fixed replies.

    True if the text has an umlaut or ß, or contains at least one common German word.
    Purely technical messages ("Kubernetes CronJob schedule") count as English.
    """
    if not text:
        return False
    lowered = text.lower()
    if any(ch in lowered for ch in "äöüß"):
        return True
    words = re.findall(r"[a-z]+", lowered)
    return any(w in _GERMAN_WORDS for w in words)
