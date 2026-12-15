"""PII redaction: personal data and secrets are masked, technical values are left alone."""
import pytest
from fastapi.testclient import TestClient

import app.main as main
from app.guardrails.pii import redact_pii, describe


@pytest.mark.parametrize("text, expected, kind", [
    ("Contact me at sweety.sharma@example.de please", "Contact me at [EMAIL] please", "EMAIL"),
    ("Call +49 151 23456789 today", "Call [PHONE] today", "PHONE"),
    ("Call 0711 1234567 today", "Call [PHONE] today", "PHONE"),
    ("My phone is +49 151 23456789. How do Jobs work?", "My phone is [PHONE]. How do Jobs work?", "PHONE"),
    ("Card: 4111 1111 1111 1111.", "Card: [CARD].", "CARD"),
    ("My IBAN is DE89 3704 0044 0532 0130 00", "My IBAN is [IBAN]", "IBAN"),
    ("Card 4111 1111 1111 1111 expires", "Card [CARD] expires", "CARD"),
    ("key gsk_abcdefghijklmnopqrstuvwxyz123456 leaked", "key [SECRET] leaked", "SECRET"),
])
def test_pii_is_masked(text, expected, kind):
    redacted, counts = redact_pii(text)
    assert redacted == expected
    assert counts == {kind: 1}


@pytest.mark.parametrize("text", [
    "Set backoffLimit: 6 and activeDeadlineSeconds: 600 on port 8080",
    "Schedule 0 */5 * * * with image nginx:1.25.3 and databricks-sdk==0.74.0",
    "Pod restarted at 2026-12-01 10:15:00, IP 10.244.0.15, Runtime 12.2 LTS",
    "Number 1234567890123456 fails the Luhn check",
    "DE00 1234 5678 9012 3456 78 fails the IBAN check",
])
def test_technical_text_is_not_changed(text):
    assert redact_pii(text) == (text, {})


def test_empty_input():
    assert redact_pii("") == ("", {})
    assert redact_pii(None) == (None, {})


def test_describe():
    assert describe({"EMAIL": 1, "PHONE": 2}) == "PII redacted: 1 EMAIL, 2 PHONE"


def test_query_endpoint_masks_question_and_answer(monkeypatch):
    seen = {}

    def fake_guard(q):
        seen["guard"] = q
        return False, None

    class FakeAgent:
        def invoke(self, state, config=None):
            seen["graph"] = state["messages"][0]["content"]
            return {"final_answer": "Write to admin@corp.com", "plan": ["Start"],
                    "status": "ok", "documents": []}

    monkeypatch.setattr(main, "guard", fake_guard)
    monkeypatch.setattr(main, "rag_agent", FakeAgent())
    r = TestClient(main.app).post("/query", json={"q": "I am anna@mail.de, how do CronJobs work?"})
    body = r.json()

    assert seen["guard"] == seen["graph"] == "I am [EMAIL], how do CronJobs work?"
    assert body["question"] == "I am [EMAIL], how do CronJobs work?"
    assert body["answer"] == "Write to [EMAIL]"
    assert body["thought_process"][:2] == ["PII redacted: 1 EMAIL", "PII redacted: 1 EMAIL (answer)"]


@pytest.mark.parametrize("text, expected", [
    ("my whatsapp number is 3488584747", "my whatsapp number is [PHONE]"),
    ("My mobile: 151 2345 6789", "My mobile: [PHONE]"),
    ("meine Handynummer ist 1512345678", "meine Handynummer ist [PHONE]"),
    ("call me on 3488584747 tomorrow", "call me on [PHONE] tomorrow"),
])
def test_bare_phone_number_after_phone_word_is_masked(text, expected):
    redacted, counts = redact_pii(text)
    assert redacted == expected
    assert counts == {"PHONE": 1}


@pytest.mark.parametrize("text", [
    "Set the port number to 8080",
    "What does Kubernetes version number 1.27.3 change?",
    "The job ran 3488584747 times",                  # long number, but no phone word
    "Use number of completions 10 and parallelism 2",
])
def test_numbers_without_phone_context_are_not_masked(text):
    assert redact_pii(text) == (text, {})
