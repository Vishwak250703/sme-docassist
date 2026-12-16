"""
ingest.py — PDF → page-aware, deduplicated chunks.

v3 changes vs. v1/v2:
- Text is extracted PER PAGE and every chunk keeps its page number, so answers can
  cite "Geschaeftsbericht.pdf, S. 4" instead of "page unknown".
- Each chunk gets a deterministic ID (file hash + page + position). Uploading the same
  file twice no longer creates duplicate vectors.
- Pages without extractable text are counted, so the UI can warn about scanned PDFs.
"""

import hashlib
import logging
from dataclasses import dataclass, field

import pymupdf
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import settings

log = logging.getLogger(__name__)


class IngestionError(ValueError):
    """Raised for files we refuse to process (too big, encrypted, not a PDF...)."""


@dataclass
class IngestResult:
    filename: str
    file_hash: str
    pages: int
    empty_pages: int
    chunks: list[Document] = field(default_factory=list)

    @property
    def looks_scanned(self) -> bool:
        # If most pages have no text layer, the PDF is almost certainly a scan
        return self.pages > 0 and self.empty_pages / self.pages > 0.5


def file_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


def _splitter() -> RecursiveCharacterTextSplitter:
    # Paragraph → line → sentence → word boundaries, in that order of preference
    return RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", "; ", ", ", " ", ""],
    )


def _clean(text: str) -> str:
    # Re-join words hyphenated across line breaks ("Umsatz-\nerlöse" → "Umsatzerlöse")
    text = text.replace("-\n", "")
    lines = [ln.strip() for ln in text.splitlines()]
    return "\n".join(ln for ln in lines if ln)


def ingest_pdf_bytes(data: bytes, filename: str) -> IngestResult:
    """Extract page-tagged chunks from raw PDF bytes (what Streamlit's uploader gives us)."""
    size_mb = len(data) / 1_048_576
    if size_mb > settings.max_file_mb:
        raise IngestionError(f"{filename}: {size_mb:.1f} MB exceeds the {settings.max_file_mb} MB limit.")

    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:  # corrupted file, not a PDF, ...
        raise IngestionError(f"{filename}: could not be opened as a PDF ({exc}).") from exc

    with doc:
        if doc.needs_pass:
            raise IngestionError(f"{filename}: is password-protected.")
        if doc.page_count > settings.max_pages_per_file:
            raise IngestionError(
                f"{filename}: {doc.page_count} pages exceeds the {settings.max_pages_per_file}-page limit."
            )

        fhash = file_hash(data)
        splitter = _splitter()
        result = IngestResult(filename=filename, file_hash=fhash, pages=doc.page_count, empty_pages=0)

        for page_index in range(doc.page_count):
            text = _clean(doc.load_page(page_index).get_text("text"))
            if len(text) < 20:
                result.empty_pages += 1
                continue
            for pos, chunk in enumerate(splitter.split_text(text)):
                page_no = page_index + 1  # humans count pages from 1
                result.chunks.append(
                    Document(
                        page_content=chunk,
                        metadata={
                            "source": filename,
                            "page": page_no,
                            "file_hash": fhash,
                            "chunk_id": f"{fhash}-p{page_no}-c{pos}",
                        },
                    )
                )

    log.info("Ingested %s: %d pages, %d chunks, %d empty pages",
             filename, result.pages, len(result.chunks), result.empty_pages)
    return result


def ingest_pdf_path(path) -> IngestResult:
    from pathlib import Path

    p = Path(path)
    return ingest_pdf_bytes(p.read_bytes(), p.name)
