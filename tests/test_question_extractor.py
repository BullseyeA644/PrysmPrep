from src.question_extractor import extract_question_items


def test_extracts_numbered_and_action_questions():
    text = """
    1. Explain the spiral model with a neat diagram. (5)
    2. Differentiate verification and validation. 10 marks
    Define software reliability and explain its importance.
    """
    items = extract_question_items(text)
    questions = [item["question"] for item in items]
    assert any("spiral model" in q.lower() for q in questions)
    assert any("verification" in q.lower() for q in questions)
    assert any("software reliability" in q.lower() for q in questions)


def test_ignores_short_headings():
    assert extract_question_items("UNIT 1\nIntroduction\n") == []
