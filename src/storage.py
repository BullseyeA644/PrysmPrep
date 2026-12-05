import json

from src.config import (
    CHUNKS_PATH,
    DOCUMENTS_PATH,
    QUESTIONS_PATH,
    ensure_storage,
)


def _read_json(path, default):
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return default


def load_state():
    ensure_storage()
    chunks = _read_json(CHUNKS_PATH, [])
    questions = _read_json(QUESTIONS_PATH, [])
    documents = _read_json(DOCUMENTS_PATH, [])
    return chunks, questions, documents


def _atomic_write(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary.replace(path)


def save_state(chunks, questions, documents):
    ensure_storage()
    _atomic_write(CHUNKS_PATH, chunks)
    _atomic_write(QUESTIONS_PATH, questions)
    _atomic_write(DOCUMENTS_PATH, documents)
