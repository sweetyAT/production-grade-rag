from app.services.text_utils import strip_null_chars


def test_strip_null_chars_removes_nul():
    assert strip_null_chars("Databricks REST API vs CLI\x00") == "Databricks REST API vs CLI"
    assert strip_null_chars("a\x00b\x00c") == "abc"


def test_strip_null_chars_keeps_normal_text_and_empty_values():
    assert strip_null_chars("kubectl get pods") == "kubectl get pods"
    assert strip_null_chars("") == ""
    assert strip_null_chars(None) is None


import pytest

from app.services.text_utils import looks_german


@pytest.mark.parametrize("text", [
    "ich habe zahnschmerzen",
    "Erzähl mir einen Witz",
    "Wie starte ich einen lokalen Kubernetes-Cluster mit Minikube?",
    "hallo",
    "Bestell mir bitte eine Pizza",
])
def test_looks_german_true(text):
    assert looks_german(text)


@pytest.mark.parametrize("text", [
    "tell me a joke",
    "How do CronJobs handle pod restarts in Kubernetes?",
    "What was the restart policy? Pods die when the node fails.",
    "Kubernetes CronJob schedule",
    "",
    None,
])
def test_looks_german_false(text):
    assert not looks_german(text)
