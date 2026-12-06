import faiss
import numpy as np

from src.config import INDEX_PATH, ensure_storage


def build_index(chunks: list[dict], embedding_model):
    """Create an in-memory cosine-similarity index."""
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
    return index


def rebuild_index(chunks: list[dict], embedding_model):
    """Build and persist the application index."""
    ensure_storage()
    if not chunks:
        INDEX_PATH.unlink(missing_ok=True)
        return None

    index = build_index(chunks, embedding_model)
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
    reranker=None,
):
    if top_k < 1 or not query.strip() or index is None or not chunks:
        return []
    if index.ntotal != len(chunks):
        return []

    query_vector = embedding_model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    query_vector = np.asarray(query_vector, dtype="float32")
    candidate_limit = max(20, top_k * 3) if reranker else top_k
    search_limit = index.ntotal if subject or year is not None else min(candidate_limit, index.ntotal)
    scores, indices = index.search(query_vector, search_limit)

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
        if len(results) >= candidate_limit:
            break
    if reranker and results:
        pairs = [(query, item["text"]) for item in results]
        relevance_scores = reranker.predict(pairs, show_progress_bar=False)
        for item, relevance in zip(results, relevance_scores, strict=True):
            item["reranker_score"] = float(relevance)
        results.sort(key=lambda item: item["reranker_score"], reverse=True)
    return results[:top_k]
