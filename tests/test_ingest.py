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


def test_chunks_carry_section_header(report, handbook):
    # Contextual chunk headers: the heading path is part of the chunk text the LLM and retrievers see
    page3 = next(c for c in report.chunks if c.metadata["page"] == 3)
    assert page3.metadata["section"].endswith("3. Umsatz nach Segmenten und Märkten")
    assert page3.metadata["section"].startswith("Havelwerk Präzisionstechnik GmbH")
    assert page3.page_content.startswith(page3.metadata["section"] + "\n\n")
    urlaub = next(c for c in handbook.chunks if c.metadata["page"] == 2)
    assert urlaub.metadata["section"] == "Havelwerk Mitarbeiterhandbuch 2026 › Urlaub"


def test_segment_trap_is_in_demo_report(report):
    # Golden item q21: segment (52 %) and overall (38 %) export share sit in the same chunk
    page3 = " ".join(c.page_content for c in report.chunks if c.metadata["page"] == 3)
    assert "Medizintechnik erreichte der Exportanteil 52 %" in page3
    assert "Über alle Segmente hinweg lag der Exportanteil bei 38 %" in page3


def _pdf(pages: list[list[tuple[str, float]]]) -> bytes:
    doc = pymupdf.open()
    for lines in pages:
        page = doc.new_page()
        y = 72
        for text, size in lines:
            page.insert_text((72, y), text, fontsize=size)
            y += size * 1.8
    return doc.tobytes()


def test_headings_detected_by_font_size_and_carried_over_pages():
    body = "Dies ist normaler Fließtext mit genug Zeichen, damit er als Seiteninhalt zählt."
    data = _pdf([
        [("Jahresbericht", 20), ("Umsatz nach Regionen", 14), (body, 10), ("2025", 16)],
        [(body, 10), (body, 10)],
    ])
    result = ingest_pdf_bytes(data, "report.pdf")
    sections = [c.metadata["section"] for c in result.chunks]
    assert sections == ["Jahresbericht › Umsatz nach Regionen"] * 2  # page 2 inherits the heading
    assert "2025" in result.chunks[0].page_content  # a big bare number is content, not a heading


def test_page_label_uses_printed_label_when_defined():
    doc = pymupdf.open()
    text = "Ein Absatz mit ausreichend Text für einen Chunk auf dieser Seite."
    for _ in range(3):
        doc.new_page().insert_text((72, 300), text, fontsize=10)  # body area, not the header margin
    # Front matter: page 1 is printed "i"; from page 2 on, arabic numbering starts at 1
    doc.set_page_labels([{"startpage": 0, "prefix": "", "style": "r", "firstpagenum": 1},
                         {"startpage": 1, "prefix": "", "style": "D", "firstpagenum": 1}])
    result = ingest_pdf_bytes(doc.tobytes(), "labelled.pdf")
    assert [(c.metadata["page"], c.metadata["page_label"]) for c in result.chunks] == [(1, "i"), (2, "1"), (3, "2")]


def test_page_label_empty_without_labels(report):
    assert {c.metadata["page_label"] for c in report.chunks} == {""}


def test_retrieval_text_drops_only_the_document_title(report):
    from ingest import retrieval_text

    page3 = next(c for c in report.chunks if c.metadata["page"] == 3)
    assert page3.metadata["doc_title"] == "Havelwerk Präzisionstechnik GmbH – Geschäftsbericht 2025"
    text = retrieval_text(page3)
    assert text.startswith("3. Umsatz nach Segmenten und Märkten\n\n")
    assert "Geschäftsbericht 2025" not in text
    assert page3.page_content.startswith(page3.metadata["doc_title"])  # the LLM still sees the title


def test_no_doc_title_when_top_level_headings_repeat():
    body = "Dies ist normaler Fließtext mit genug Zeichen, damit er als Seiteninhalt zählt."
    data = _pdf([[("1. Markt", 16), (body, 10)], [("2. Finanzen", 16), (body, 10)]])
    result = ingest_pdf_bytes(data, "chapters.pdf")
    assert {c.metadata["doc_title"] for c in result.chunks} == {""}  # chapters are context, keep them


_BODY = ("Der Mittelstand investierte im Berichtsjahr vorsichtiger als in den Jahren davor, "
         "vor allem kleine Unternehmen hielten sich zurück.")


def _kfw_like_pdf() -> bytes:
    """KfW-Mittelstandspanel-style layout: running header, callout, caption, numbered sections."""
    pages = [
        [("KfW-Mittelstandspanel 2025", 22), ("1. Überblick", 15), (_BODY, 10), (_BODY, 10)],
        [("2. Investitionen", 15), (_BODY, 10),
         ("30,7 %", 28),                                          # big-number callout
         ("der Unternehmen investierten 2024 in neue Anlagen", 10),
         ("Grafik 3: Investitionsquote nach Größenklassen", 12),  # caption, set larger than body
         (_BODY, 10),
         ("2.1 Digitalisierung", 13), (_BODY, 10), (_BODY, 10)],
        [(_BODY, 10), ("3. Ausblick", 15), (_BODY, 10), (_BODY, 10)],
        [(_BODY, 10), (_BODY, 10)],
    ]
    doc = pymupdf.open()
    for n, lines in enumerate(pages, start=1):
        page = doc.new_page()
        page.insert_text((72, 30), f"KfW Research Seite {n}", fontsize=8)  # running header
        y = 80
        for text, size in lines:
            page.insert_text((72, y), text, fontsize=size)
            y += size * 1.8
    return doc.tobytes()


def test_kfw_like_layout_gets_correct_section_paths():
    result = ingest_pdf_bytes(_kfw_like_pdf(), "kfw.pdf")
    t = "KfW-Mittelstandspanel 2025"
    paths = {(c.metadata["page"], c.metadata["section"]) for c in result.chunks}
    assert paths == {
        (1, f"{t} › 1. Überblick"),
        (2, f"{t} › 2. Investitionen"),                       # callout and caption are not headings
        (2, f"{t} › 2. Investitionen › 2.1 Digitalisierung"),
        (3, f"{t} › 2. Investitionen › 2.1 Digitalisierung"),  # carried over the page break
        (3, f"{t} › 3. Ausblick"),                             # new chapter resets "2.1"
        (4, f"{t} › 3. Ausblick"),
    }
    assert {c.metadata["doc_title"] for c in result.chunks} == {t}
    text = "\n".join(c.page_content for c in result.chunks)
    assert "KfW Research" not in text                          # running header stripped
    assert "30,7 %" in text and "Grafik 3: Investitionsquote" in text  # kept as content


def test_unreliable_outline_falls_back_to_title_only():
    # Five large short lines per page look like headings but are a list/table: not an outline
    rows = [(f"Region {name} Wert", 14) for name in ("Nord", "Süd", "Ost", "West", "Mitte")]
    data = _pdf([[("Marktbericht", 22), *rows, (_BODY, 10)], [*rows, (_BODY, 10)]])
    result = ingest_pdf_bytes(data, "list.pdf")
    assert {c.metadata["section"] for c in result.chunks} == {"Marktbericht"}


def test_heading_candidates_rejected():
    from ingest import _is_heading, _Line

    def line(text, size=14):
        return _Line(text=text, size=size, bold=True, block_lines=1)

    assert _is_heading(line("2. Investitionen im Mittelstand"), body=10)
    assert _is_heading(line("2.1 Digitalisierung"), body=10)
    assert _is_heading(line("Mittelstand 2025 im Überblick"), body=10)
    for text in ("30,7 %", "2,3 Mio. €", "Grafik 3: Investitionsquote", "Tabelle 2: Umsatz",
                 "+12 % ggü. Vorjahr", "Abbildung 1: Entwicklung", "Quelle: KfW-Mittelstandspanel 2025",
                 "Die Investitionen sind deutlich gesunken.",
                 "Ein sehr langer Satz mit deutlich mehr als zwölf Wörtern der keine Überschrift ist hier"):
        assert not _is_heading(line(text), body=10), text


def test_outline_bookmarks_give_section_paths():
    # KfW style: chapters in body-size bold (font sizes can't tell their level), but the PDF has an
    # outline. Bookmarks keep layout hyphens ("Rezes-sionsjahr") and may include junk entries.
    doc = pymupdf.open()
    content = [
        [("Mittelstand im Rezessionsjahr", True), (_BODY, False), (_BODY, False)],
        [(_BODY, False), ("Investitionen bleiben schwach", True), (_BODY, False)],
        [(_BODY, False), (_BODY, False)],
    ]
    for lines in content:
        page = doc.new_page()
        y = 120
        for text, bold in lines:
            page.insert_text((72, y), text, fontsize=10, fontname="hebo" if bold else "helv")
            y += 18
    doc.set_metadata({"title": "KfW-Mittelstandspanel 2025"})
    doc.set_toc([[1, "Neues Lesezeichen", 1],
                 [2, "Mittelstand im Rezes-sionsjahr", 1],
                 [2, "Investitionen bleiben schwach", 2],
                 [3, "Ausblick", 3]])            # title not printed on its page → opens at the top
    result = ingest_pdf_bytes(doc.tobytes(), "outline.pdf")
    t = "KfW-Mittelstandspanel 2025"
    paths = [(c.metadata["page"], c.metadata["section"]) for c in result.chunks]
    assert paths == [
        (1, f"{t} › Mittelstand im Rezessionsjahr"),
        (2, f"{t} › Mittelstand im Rezessionsjahr"),   # text before the next printed heading
        (2, f"{t} › Investitionen bleiben schwach"),
        (3, f"{t} › Investitionen bleiben schwach › Ausblick"),
    ]
    text = "\n".join(c.page_content.split("\n\n", 1)[1] for c in result.chunks)
    assert "Investitionen bleiben schwach" not in text  # printed heading moved into the header


def test_alternating_running_headers_are_stripped():
    pages = []
    for n in range(1, 7):
        top = "KfW Research" if n % 2 else "KfW-Mittelstandspanel 2025"   # even/odd page headers
        pages.append([(top, 10, 30), (_BODY, 10, 300), (f"Seite {n}", 8, 815)])
    doc = pymupdf.open()
    for lines in pages:
        page = doc.new_page()
        for text, size, y in lines:
            page.insert_text((72, y), text, fontsize=size)
    text = "\n".join(c.page_content for c in ingest_pdf_bytes(doc.tobytes(), "alt.pdf").chunks)
    assert "KfW Research" not in text and "Seite" not in text and "Mittelstandspanel" not in text
