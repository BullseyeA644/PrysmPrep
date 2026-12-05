from src.chunking import chunk_text


def test_empty_text_returns_empty_list():
    assert chunk_text("") == []


def test_short_text_stays_in_one_chunk():
    assert chunk_text("A short paragraph.") == ["A short paragraph."]


def test_long_text_is_split():
    text = "This is a sentence. " * 120
    chunks = chunk_text(text, chunk_size=250, overlap=40)
    assert len(chunks) > 1
    assert all(chunks)
    assert all(len(chunk) <= 260 for chunk in chunks)
