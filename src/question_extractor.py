import re

QUESTION_START = re.compile(
    r"^(?:(?:q(?:uestion)?\s*)?\d{1,2}\s*[\).:-]\s+|[a-h]\)\s+)",
    re.IGNORECASE,
)
ACTION_START = re.compile(
    r"^(?:define|explain|describe|discuss|differentiate|distinguish|compare|"
    r"derive|calculate|write|state|list|what|why|how|give|draw|illustrate|"
    r"show|prove|evaluate|analyse|analyze)\b",
    re.IGNORECASE,
)
MARKS_END = re.compile(r"(?:\(\s*(\d+)\s*\)|\[\s*(\d+)\s*\]|\b(\d+)\s*marks?)\s*$", re.IGNORECASE)


def _clean_line(line: str) -> str:
    line = re.sub(r"\s+", " ", line).strip()
    line = re.sub(r"^(?:q(?:uestion)?\s*)?\d{1,2}\s*[\).:-]\s*", "", line, flags=re.I)
    line = re.sub(r"^[a-h]\)\s*", "", line, flags=re.I)
    return line.strip(" \t•-")


def _is_question_start(line: str) -> bool:
    if len(line.strip()) < 18:
        return False
    return bool(
        "?" in line
        or QUESTION_START.match(line.strip())
        or ACTION_START.match(line.strip())
    )


def _extract_marks(text: str):
    match = MARKS_END.search(text)
    if not match:
        return text.strip(), None
    marks = next((group for group in match.groups() if group), None)
    cleaned = text[: match.start()].strip()
    return cleaned, int(marks) if marks else None


def extract_question_items(page_text: str) -> list[dict]:
    """Heuristically extract question-like lines from selectable PDF text."""
    candidates = []
    current = ""

    for raw_line in (page_text or "").splitlines():
        line = re.sub(r"\s+", " ", raw_line).strip()
        if not line:
            continue

        if _is_question_start(line):
            if current:
                candidates.append(current)
            current = line
        elif current and len(current) < 500:
            # PDF extraction often wraps one question over multiple lines.
            if not re.match(r"^(?:page\s+\d+|continued|turn over)$", line, re.I):
                current += " " + line

    if current:
        candidates.append(current)

    results = []
    seen = set()
    for candidate in candidates:
        cleaned = _clean_line(candidate)
        cleaned, marks = _extract_marks(cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        if len(cleaned) < 18 or len(cleaned) > 600:
            continue
        key = re.sub(r"[^a-z0-9]+", "", cleaned.lower())
        if key and key not in seen:
            seen.add(key)
            results.append({"question": cleaned, "marks": marks})
    return results
