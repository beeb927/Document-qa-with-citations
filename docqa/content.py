from dataclasses import dataclass
from io import BytesIO
from pypdf import PdfReader
from pypdf.errors import PdfReadError


@dataclass(frozen=True)
class Passage:
    page: int
    start: int
    body: str


def chunk_pages(pages: list[str], size: int = 650, overlap: int = 90) -> list[Passage]:
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("Invalid chunk size or overlap")
    chunks = []
    for number, page in enumerate(pages, 1):
        start = 0
        while start < len(page):
            end = min(start + size, len(page))
            if end < len(page):
                whitespace = page.rfind(" ", start + size // 2, end)
                if whitespace != -1:
                    end = whitespace
            raw = page[start:end]
            body = raw.strip()
            if body:
                chunks.append(Passage(number, start + len(raw) - len(raw.lstrip()), body))
            if end >= len(page):
                break
            start = max(start + 1, end - overlap)
    return chunks


def pdf_pages(data: bytes, max_pages: int = 40, max_chars: int = 100_000) -> list[str]:
    try:
        reader = PdfReader(BytesIO(data))
        if reader.is_encrypted:
            raise ValueError("Encrypted PDFs are unsupported")
        if len(reader.pages) > max_pages:
            raise ValueError(f"PDF exceeds the {max_pages}-page limit")
        result = []
        total = 0
        for page in reader.pages:
            text = page.extract_text() or ""
            total += len(text)
            if total > max_chars:
                raise ValueError("PDF exceeds the extracted-text limit")
            result.append(text)
        return result
    except (PdfReadError, OSError, RecursionError) as exc:
        raise ValueError("Could not read the PDF") from exc
