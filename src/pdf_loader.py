from io import BytesIO
from pypdf import PdfReader


def extract_pdf_pages(file_bytes: bytes) -> list[dict]:
    """Return one record per page. Page numbers are one-based."""
    reader = PdfReader(BytesIO(file_bytes))
    pages = []
    for page_number, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""
        pages.append({"page": page_number, "text": text.strip()})
    return pages
