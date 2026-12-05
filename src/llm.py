def generate_answer(
    question: str,
    retrieved_chunks: list[dict],
    api_key: str,
    model_name: str = "gemini-2.5-flash",
) -> str:
    """Generate an answer grounded in retrieved context using Google's GenAI SDK."""
    from google import genai

    context_parts = []
    for number, item in enumerate(retrieved_chunks, start=1):
        filename = item.get("filename") or item.get("source") or "Unknown file"
        page = item.get("page")
        subject = item.get("subject") or "General"
        year = item.get("year") or "Year not set"
        location = f"page {page}" if page else "question-bank entry"
        context_parts.append(
            f"[S{number}] Source: {filename}, {subject}, {year}, {location}\n"
            f"Passage: {item.get('text', '')}"
        )

    prompt = f"""
You are PrysmPrep, an exam preparation assistant.

Answer the student's question using only the source passages below.
Rules:
- Do not invent facts, marks, years, or question wording.
- If the sources do not contain enough information, say so clearly.
- Explain concepts in simple, exam-friendly language.
- Cite supporting passages using [S1], [S2], and so on.
- If the student asks for a list, use a clear numbered list.
- Keep the answer focused on the question.

STUDENT QUESTION:
{question}

RETRIEVED SOURCE PASSAGES:
{chr(10).join(context_parts)}
""".strip()

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
    )
    answer = getattr(response, "text", None)
    if not answer:
        raise RuntimeError("The model returned an empty response.")
    return answer.strip()
