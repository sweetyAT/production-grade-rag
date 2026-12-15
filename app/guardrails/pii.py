"""
PII redaction: masks personal data and secrets in user questions (before they reach the
guardrail LLM, the RAG pipeline, the conversation memory and the logs) and in answers
(before they are returned).

Rule-based (regular expressions + checksums), so it costs no LLM calls. Checksums keep
false positives low: IBANs must pass the mod-97 check, card numbers the Luhn check, and
phone numbers need a "+" country code or a leading 0 plus at least 8 digits, so version
numbers, ports, cron expressions and Kubernetes values stay untouched.
A bare number without "+" or 0 (e.g. "my WhatsApp number is 3488584747") is masked only when
a phone word (phone, mobile, WhatsApp, number, Handy, ...) comes shortly before it.
"""
import re

PLACEHOLDERS = {
    "SECRET": "[SECRET]",
    "EMAIL": "[EMAIL]",
    "IBAN": "[IBAN]",
    "CARD": "[CARD]",
    "PHONE": "[PHONE]",
}

# API keys / tokens with well-known prefixes, and JSON Web Tokens
_SECRET = re.compile(
    r"\b(?:"
    r"sk-[A-Za-z0-9_\-]{16,}"            # OpenAI-style
    r"|gsk_[A-Za-z0-9]{20,}"             # Groq
    r"|gh[pousr]_[A-Za-z0-9]{20,}"       # GitHub
    r"|AKIA[0-9A-Z]{16}"                 # AWS access key id
    r"|AIza[0-9A-Za-z_\-]{35}"           # Google API key
    r"|pylf_[A-Za-z0-9_\-]{20,}"         # Logfire
    r"|xox[abposr]-[A-Za-z0-9\-]{10,}"   # Slack
    r"|eyJ[A-Za-z0-9_\-]{8,}\.eyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}"  # JWT
    r")"
)
_EMAIL = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
_IBAN = re.compile(r"\b[A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]{4}){2,7}(?:[ ]?[A-Z0-9]{1,3})?\b")
_CARD = re.compile(r"(?<![\w.])(?:\d[ \-]?){12,18}\d(?!\w|\.\d)")
_PHONE = re.compile(
    r"(?<![\w.+])(?:\+\d{1,3}|0)(?:[ \-/]?\(?\d{1,5}\)?){2,6}(?!\w|\.\d)"
)

# Phone numbers without "+" or a leading 0: only right after a phone word, 8-15 digits
_PHONE_CONTEXT = re.compile(
    r"(?i)\b(?:phone|telephone|tel|mobile|cell|whats\s?app|number|nummer|handy|telefon|mobil|handynummer|telefonnummer|mobilnummer|rufnummer|call(?:\s+me)?)\b"
    r"[^\d\n]{0,25}?"                      # a few words in between, no digits
    r"(?<![\w.+])(\d(?:[ \-/]?\d){7,14})(?!\w|\.\d)"
)


def _iban_ok(raw: str) -> bool:
    s = raw.replace(" ", "")
    if not 15 <= len(s) <= 34:
        return False
    rearranged = s[4:] + s[:4]
    digits = "".join(str(int(c, 36)) for c in rearranged)
    return int(digits) % 97 == 1


def _luhn_ok(raw: str) -> bool:
    digits = [int(c) for c in raw if c.isdigit()]
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def _phone_ok(raw: str) -> bool:
    return sum(c.isdigit() for c in raw) >= 8


def redact_pii(text: str | None) -> tuple[str | None, dict[str, int]]:
    """
    Replace personal data and secrets with placeholders such as [EMAIL].

    Returns (redacted_text, counts), e.g. ("Mail me at [EMAIL]", {"EMAIL": 1}).
    """
    if not text:
        return text, {}

    counts: dict[str, int] = {}

    def sub(pattern, kind, text, check=None):
        def repl(m):
            if check and not check(m.group(0)):
                return m.group(0)
            counts[kind] = counts.get(kind, 0) + 1
            return PLACEHOLDERS[kind]
        return pattern.sub(repl, text)

    # Order matters: secrets and e-mails first, then numbers (IBAN before card before phone)
    text = sub(_SECRET, "SECRET", text)
    text = sub(_EMAIL, "EMAIL", text)
    text = sub(_IBAN, "IBAN", text, _iban_ok)
    text = sub(_CARD, "CARD", text, _luhn_ok)
    text = sub(_PHONE, "PHONE", text, _phone_ok)

    def phone_in_context(m):
        counts["PHONE"] = counts.get("PHONE", 0) + 1
        return m.group(0)[: m.start(1) - m.start(0)] + PLACEHOLDERS["PHONE"]

    text = _PHONE_CONTEXT.sub(phone_in_context, text)
    return text, counts


def describe(counts: dict[str, int]) -> str:
    """'PII redacted: 1 EMAIL, 1 PHONE' for the thought process."""
    return "PII redacted: " + ", ".join(f"{n} {k}" for k, n in counts.items())
