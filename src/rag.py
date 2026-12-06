def fallback_answer(retrieved_chunks: list[dict]) -> str:
    """Useful retrieval-only mode when no LLM API key is configured."""
    lines = [
        "I found these relevant passages. Add a Gemini API key in the sidebar "
        "to turn retrieved context into a generated answer."
    ]
    for number, item in enumerate(retrieved_chunks, start=1):
        filename = item.get("source") or item.get("filename") or "Unknown file"
        page = item.get("page")
        location = f", page {page}" if page else ""
        lines.append(
            f"\n\n[S{number}] **{filename}{location}**\n\n"
            f"{item.get('text', '')}"
        )
    return "\n".join(lines)
