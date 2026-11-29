"""Paragraph-based chunker."""
from app.ingestion.chunking.splitter import chunk_text


def test_empty_text_gives_no_chunks():
    assert chunk_text("   ") == []


def test_small_paragraphs_are_merged():
    assert chunk_text("para one\n\npara two") == ["para one\n\npara two"]


def test_paragraphs_split_at_chunk_size():
    text = "\n\n".join(["x" * 600] * 5)  # 5 paragraphs of 600 chars
    chunks = chunk_text(text, chunk_size=1500)
    assert len(chunks) > 1
    assert all(len(c) <= 1500 for c in chunks)
