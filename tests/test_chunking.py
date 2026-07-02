from rag.core.chunking import chunk_text


def test_chunk_text_returns_empty_for_blank_input():
    assert chunk_text("   ", chunk_size=50, chunk_overlap=10) == []


def test_chunk_text_splits_paragraphs_into_sections():
    text = (
        "Frequently Asked Questions\n\n"
        "Q: What are your business hours?\n"
        "A: Monday through Friday.\n\n"
        "Q: How do I reset my password?\n"
        "A: Click Forgot password."
    )
    chunks = chunk_text(text, chunk_size=800, chunk_overlap=100)
    assert len(chunks) == 3
    assert "business hours" in chunks[1]
    assert "reset my password" in chunks[2]


def test_chunk_text_returns_single_chunk_for_short_text():
    text = "Short document."
    assert chunk_text(text, chunk_size=100, chunk_overlap=10) == [text]


def test_chunk_text_splits_long_text_with_overlap():
    text = "Paragraph one.\n\n" + ("word " * 80)
    chunks = chunk_text(text, chunk_size=100, chunk_overlap=20)
    assert len(chunks) > 1
    assert all(len(chunk) <= 100 for chunk in chunks)
