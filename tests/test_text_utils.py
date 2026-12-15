from app.services.text_utils import strip_null_chars


def test_strip_null_chars_removes_nul():
    assert strip_null_chars("Databricks REST API vs CLI\x00") == "Databricks REST API vs CLI"
    assert strip_null_chars("a\x00b\x00c") == "abc"


def test_strip_null_chars_keeps_normal_text_and_empty_values():
    assert strip_null_chars("kubectl get pods") == "kubectl get pods"
    assert strip_null_chars("") == ""
    assert strip_null_chars(None) is None
