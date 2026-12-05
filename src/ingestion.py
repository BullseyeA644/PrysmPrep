import csv
import hashlib
import io
from datetime import datetime

from src.chunking import chunk_text
from src.pdf_loader import extract_pdf_pages
from src.question_extractor import extract_question_items


def get_document_id(file_bytes: bytes) -> str:
    return hashlib.sha256(file_bytes).hexdigest()[:20]


def _to_optional_int(value):
    if value is None or str(value).strip() == "":
        return None
    try:
        return int(float(str(value).strip()))
    except (TypeError, ValueError):
        return None


def ingest_pdf(
    file_bytes: bytes,
    filename: str,
    subject: str,
    year: int,
):
    doc_id = get_document_id(file_bytes)
    pages = extract_pdf_pages(file_bytes)
    chunks = []
    questions = []
    no_text_pages = []

    for page_record in pages:
        page_number = page_record["page"]
        text = page_record["text"]
        if not text:
            no_text_pages.append(page_number)
            continue

        for chunk_number, piece in enumerate(chunk_text(text), start=1):
            chunks.append(
                {
                    "id": f"{doc_id}-p{page_number}-c{chunk_number}",
                    "doc_id": doc_id,
                    "filename": filename,
                    "source": filename,
                    "subject": subject or "General",
                    "year": int(year),
                    "page": page_number,
                    "kind": "page_chunk",
                    "marks": None,
                    "text": piece,
                }
            )

        for question_number, item in enumerate(extract_question_items(text), start=1):
            questions.append(
                {
                    "id": f"{doc_id}-p{page_number}-q{question_number}",
                    "doc_id": doc_id,
                    "filename": filename,
                    "source": filename,
                    "subject": subject or "General",
                    "year": int(year),
                    "page": page_number,
                    "marks": item.get("marks"),
                    "question": item["question"],
                }
            )

    document = {
        "doc_id": doc_id,
        "filename": filename,
        "subject": subject or "General",
        "year": int(year),
        "page_count": len(pages),
        "question_count": len(questions),
        "uploaded_at": datetime.now().isoformat(timespec="seconds"),
        "kind": "pdf",
    }
    return chunks, questions, document, no_text_pages


def ingest_csv(file_bytes: bytes, filename: str):
    text = file_bytes.decode("utf-8-sig")
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise ValueError("The CSV file is empty or has no header row.")

    field_lookup = {name.strip().lower(): name for name in reader.fieldnames if name}
    question_column = field_lookup.get("question") or field_lookup.get("text")
    if not question_column:
        raise ValueError("CSV needs a 'question' column (or a 'text' column).")

    doc_id = get_document_id(file_bytes)
    chunks = []
    questions = []

    for row_number, row in enumerate(reader, start=1):
        question = (row.get(question_column) or "").strip()
        if not question:
            continue

        def value(name, default=""):
            column = field_lookup.get(name)
            return (row.get(column) or default).strip() if column else default

        subject = value("subject", "General") or "General"
        year = _to_optional_int(value("year"))
        marks = _to_optional_int(value("marks"))
        source = value("source", filename) or filename
        page = _to_optional_int(value("page"))

        record = {
            "id": f"{doc_id}-row{row_number}",
            "doc_id": doc_id,
            "filename": filename,
            "source": source,
            "subject": subject,
            "year": year,
            "page": page,
            "marks": marks,
            "question": question,
        }
        questions.append(record)
        chunks.append(
            {
                **record,
                "kind": "question",
                "text": question,
            }
        )

    if not questions:
        raise ValueError("No non-empty questions were found in the CSV.")

    document = {
        "doc_id": doc_id,
        "filename": filename,
        "subject": "Multiple subjects",
        "year": None,
        "page_count": "-",
        "question_count": len(questions),
        "uploaded_at": datetime.now().isoformat(timespec="seconds"),
        "kind": "csv",
    }
    return chunks, questions, document
