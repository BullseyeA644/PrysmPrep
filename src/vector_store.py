from pathlib import Path

import faiss
import numpy as np

from src.config import INDEX_PATH, ensure_storage


def rebuild_index(chunks: list[dict], embedding_model):
    """Create a cosine-similarity FAISS index from normalized embeddings."""
    ensure_storage()
    if not chunks:
        if INDEX_PATH.exists():
            INDEX_PATH.unlink()
        return None

    texts = [str(item.get("text", "")) for item in chunks]
    vectors = embedding_model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=len(texts) > 40,
    )
    vectors = np.asarray(vectors, dtype="float32")
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    temporary = INDEX_PATH.with_suffix(".tmp")
    faiss.write_index(index, str(temporary))
    temporary.replace(INDEX_PATH)
    return index


def load_index():
    if not INDEX_PATH.exists():
        return None
    try:
        return faiss.read_index(str(INDEX_PATH))
    except Exception:
        return None


def search_chunks(
    query: str,
    embedding_model,
    index,
    chunks: list[dict],
    top_k: int = 5,
    subject: str | None = None,
    year: int | None = None,
):
    if not query.strip() or index is None or not chunks:
        return []
    if index.ntotal != len(chunks):
        return []

    query_vector = embedding_model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    query_vector = np.asarray(query_vector, dtype="float32")
    scores, indices = index.search(query_vector, index.ntotal)

    results = []
    for score, position in zip(scores[0], indices[0]):
        if position < 0:
            continue
        item = chunks[int(position)]
        if subject and item.get("subject") != subject:
            continue
        if year is not None and item.get("year") != year:
            continue
        result = dict(item)
        result["score"] = float(score)
        results.append(result)
        if len(results) >= top_k:
            break
    return results
