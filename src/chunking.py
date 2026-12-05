import re


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 150) -> list[str]:
    """Split text into overlapping chunks while trying to respect sentence boundaries."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be between 0 and chunk_size - 1")

    cleaned = re.sub(r"[ \t]+", " ", (text or "")).strip()
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks = []
    start = 0
    text_length = len(cleaned)

    while start < text_length:
        end = min(start + chunk_size, text_length)
        if end < text_length:
            candidates = [
                cleaned.rfind("\n", start, end),
                cleaned.rfind(". ", start, end),
                cleaned.rfind("? ", start, end),
                cleaned.rfind("! ", start, end),
                cleaned.rfind(" ", start, end),
            ]
            boundary = max(candidates)
            if boundary > start + int(chunk_size * 0.55):
                end = boundary + 1

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= text_length:
            break
        next_start = max(start + 1, end - overlap)
        start = next_start

    return chunks
