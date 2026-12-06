from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
STORAGE_DIR = BASE_DIR / "storage"
CHUNKS_PATH = STORAGE_DIR / "chunks.json"
QUESTIONS_PATH = STORAGE_DIR / "questions.json"
DOCUMENTS_PATH = STORAGE_DIR / "documents.json"
INDEX_PATH = STORAGE_DIR / "faiss.index"
DEMO_CSV_PATH = BASE_DIR / "data" / "demo_question_bank.csv"

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 150


def ensure_storage():
    STORAGE_DIR.mkdir(parents=True, exist_ok=True)
