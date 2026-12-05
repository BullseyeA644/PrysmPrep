def find_repeated_questions(
    questions: list[dict],
    embedding_model,
    threshold: float = 0.84,
) -> list[dict]:
    """
    Group semantically similar questions from the same subject.
    A group is reported only when it contains at least two distinct years.
    """
    import numpy as np

    items = [
        q for q in questions
        if q.get("question") and q.get("year") is not None
    ]
    if len(items) < 2:
        return []

    texts = [q["question"] for q in items]
    vectors = embedding_model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=len(texts) > 40,
    )
    vectors = np.asarray(vectors, dtype="float32")
    similarities = vectors @ vectors.T

    parent = list(range(len(items)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        root_a, root_b = find(a), find(b)
        if root_a != root_b:
            parent[root_b] = root_a

    for i in range(len(items)):
        subject_i = str(items[i].get("subject", "General")).strip().lower()
        for j in range(i + 1, len(items)):
            subject_j = str(items[j].get("subject", "General")).strip().lower()
            if subject_i != subject_j:
                continue
            if items[i].get("year") == items[j].get("year"):
                continue
            if float(similarities[i, j]) >= threshold:
                union(i, j)

    grouped = {}
    for i, item in enumerate(items):
        grouped.setdefault(find(i), []).append(item)

    results = []
    for group_items in grouped.values():
        years = sorted({item.get("year") for item in group_items})
        if len(years) < 2:
            continue
        representative = max(
            group_items,
            key=lambda item: len(item.get("question", "")),
        )["question"]
        results.append(
            {
                "representative": representative,
                "years": years,
                "items": sorted(
                    group_items,
                    key=lambda item: (item.get("year") or 0, item.get("question", "")),
                ),
            }
        )

    results.sort(key=lambda group: (-len(group["years"]), group["representative"]))
    return results
