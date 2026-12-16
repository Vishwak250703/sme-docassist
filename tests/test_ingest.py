import pymupdf
import pytest

from ingest import IngestionError, ingest_pdf_bytes


def test_chunks_carry_page_numbers(report):
    assert report.pages == 6
    pages = {c.metadata["page"] for c in report.chunks}
    assert pages == {1, 2, 3, 4, 5, 6}
    page4 = " ".join(c.page_content for c in report.chunks if c.metadata["page"] == 4)
    assert "HW-2025-0815" in page4


def test_chunk_ids_are_unique_and_deterministic(report, handbook):
    ids = [c.metadata["chunk_id"] for c in report.chunks + handbook.chunks]
    assert len(ids) == len(set(ids))
    assert ids[0].startswith(report.file_hash)


def test_rejects_non_pdf():
    with pytest.raises(IngestionError):
        ingest_pdf_bytes(b"definitely not a pdf", "x.pdf")


def test_rejects_oversized(monkeypatch):
    import ingest

    monkeypatch.setattr(ingest, "settings", type("S", (), {"max_file_mb": 0, "max_pages_per_file": 300})())
    with pytest.raises(IngestionError, match="exceeds"):
        ingest_pdf_bytes(b"%PDF-1.4" + b"0" * 2000, "big.pdf")


def test_detects_scanned_pdf():
    doc = pymupdf.open()
    for _ in range(3):
        doc.new_page()  # pages without any text layer
    result = ingest_pdf_bytes(doc.tobytes(), "scan.pdf")
    assert result.chunks == []
    assert result.looks_scanned
