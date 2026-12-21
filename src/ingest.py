"""
ingest.py — PDF → page-aware, deduplicated chunks.

v3 changes vs. v1/v2:
- Text is extracted PER PAGE and every chunk keeps its page number, so answers can
  cite "Geschaeftsbericht.pdf, S. 4" instead of "page unknown".
- Each chunk gets a deterministic ID (file hash + page + position). Uploading the same
  file twice no longer creates duplicate vectors.
- Pages without extractable text are counted, so the UI can warn about scanned PDFs.

v3.1:
- Contextual chunk headers: every chunk starts with its section heading path
  ("Geschäftsbericht 2025 › 3. Umsatz nach Segmenten"), so a chunk that says "lag bei 33 %"
  still carries which section, segment or year that figure belongs to. Headings are detected
  from font size/weight, since most PDFs (including ours) have no outline. Candidates that are
  numbers, captions ("Grafik 3:"), sentences or long lines are rejected; running headers/footers
  ("KfW Research Seite 3") are removed first; if the outline still looks unreliable, chunks get
  only the document title, because a wrong path is worse than none.
- Each chunk stores the printed page label (PyMuPDF page.get_label()) when the PDF defines one,
  so citations can say "page iv" / "page 12" instead of the physical page index.
"""

import hashlib
import logging
import re
from collections import Counter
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


HEADER_SEP = " › "
_BOLD = 1 << 4  # PyMuPDF span flag
_MAX_HEADING_CHARS = 120
_MAX_HEADING_WORDS = 12
_MAX_HEADER_LEVELS = 3

# Figure/table captions and source lines are set large or bold in many reports, but they are not
# section headings: "Grafik 3: Investitionen nach Größenklassen", "Quelle: KfW-Mittelstandspanel".
_CAPTION_RE = re.compile(
    r"^(?:(?:grafik|tabelle|abbildung|abb\.|tab\.|diagramm|übersicht|figure|fig\.|table|chart|exhibit)"
    r"\s*\d+[a-z]?\s*[:.]|(?:quelle|quellen|source|sources|anmerkung|anmerkungen|hinweis|note|notes)\s*:)",
    re.IGNORECASE,
)

# Running headers/footers: lines in the top/bottom margin that repeat on many pages once digits are
# ignored ("KfW Research Seite 3", "– 12 –"). They are noise in every chunk and look like headings.
_MARGIN = 0.1               # top/bottom 10 % of the page height
_RUNNING_MIN_PAGES = 3
_RUNNING_MIN_SHARE = 0.3    # … on 30 % of the pages: reports often alternate even/odd-page headers

# Detection is "not confident" when the result looks like noise rather than a document outline;
# then every chunk gets only the document title, because a wrong path is worse than none.
_MAX_HEADINGS_PER_PAGE = 4.0
_MAX_HEADING_CHAR_SHARE = 0.25
_MAX_HEADING_SIZES = 4


@dataclass
class _Line:
    text: str
    size: float
    bold: bool
    block_lines: int
    block: int = 0      # block index on its page (lines continuing a caption share its block)
    y: float = 0.5      # vertical centre as a fraction of the page height
    top: float = 0.0    # absolute y of the line box (pt), to merge headings wrapped over lines
    bottom: float = 0.0


def _page_lines(page) -> list[_Line]:
    lines = []
    height = page.rect.height or 1.0
    for b_index, block in enumerate(page.get_text("dict")["blocks"]):
        if block.get("type") != 0:  # 0 = text, 1 = image
            continue
        block_lines = block.get("lines", [])
        for line in block_lines:
            spans = [s for s in line["spans"] if s["text"].strip()]
            if not spans:
                continue
            x0, y0, x1, y1 = line["bbox"]
            lines.append(_Line(
                text="".join(s["text"] for s in line["spans"]).strip(),
                size=round(max(s["size"] for s in spans), 1),
                bold=all(s["flags"] & _BOLD for s in spans),
                block_lines=len(block_lines),
                block=b_index,
                y=((y0 + y1) / 2) / height,
                top=y0,
                bottom=y1,
            ))
    return lines


def _running_key(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"\d+", "#", text.lower())).strip()


def _strip_running_lines(pages: list[list[_Line]]) -> list[list[_Line]]:
    """Drop header/footer lines that repeat (digits ignored) in the page margins of many pages."""
    if len(pages) < _RUNNING_MIN_PAGES:
        return pages

    def in_margin(ln: _Line) -> bool:
        return ln.y < _MARGIN or ln.y > 1 - _MARGIN

    seen = Counter()
    for lines in pages:
        seen.update({_running_key(ln.text) for ln in lines if in_margin(ln)})
    needed = max(_RUNNING_MIN_PAGES, _RUNNING_MIN_SHARE * len(pages))
    running = {k for k, n in seen.items() if n >= needed}
    return [[ln for ln in lines if not (in_margin(ln) and _running_key(ln.text) in running)] for lines in pages]


def _body_size(pages: list[list[_Line]]) -> float:
    """The font size most characters are set in = running text."""
    sizes = Counter()
    for lines in pages:
        for ln in lines:
            sizes[ln.size] += len(ln.text)
    return sizes.most_common(1)[0][0] if sizes else 0.0


def _is_heading(ln: _Line, body: float, continuation: bool = False) -> bool:
    """continuation: the line directly continues a heading line above (wrapped heading)."""
    text = ln.text
    if not continuation and text[:1].islower():  # the tail of a wrapped caption or sentence
        return False
    if not (3 <= len(text) <= _MAX_HEADING_CHARS) or len(text.split()) > _MAX_HEADING_WORDS:
        return False
    if _is_numeric_callout(text):
        return False
    if text.endswith((".", ":", ",", ";")) or _CAPTION_RE.match(text):  # sentences, captions, sources
        return False
    if ln.size >= body * 1.15:
        return True
    # Same-size bold line standing on its own (sub-headings in many reports)
    return ln.bold and ln.block_lines <= 2 and ln.size >= body * 0.95


_CALLOUT_RE = re.compile(r"^[-+±]?\d[\d.,]*\s*(?:%|‰|€|\$|prozent|mio\b|mrd\b|tsd\b|eur\b|euro\b)", re.IGNORECASE)


def _is_numeric_callout(text: str) -> bool:
    """Mostly digits/% rather than words: "30,7 %", "2,3 Mio. €", "2025", "+12 % ggü. Vorjahr".

    Section numbers are not callouts: "2.1 Digitalisierung" has one numeric token and then words.
    """
    tokens = text.split()
    letterless = sum(not any(ch.isalpha() for ch in t) for t in tokens)
    return (sum(ch.isalpha() for ch in text) < 2 or letterless > len(tokens) / 2
            or bool(_CALLOUT_RE.match(text)))


def _sections(pages: list[list[_Line]], fallback_title: str = "") -> tuple[list[list[tuple[str, str]]], str]:
    """Per page: (heading path, body text) segments, plus the document title ("" if none).

    Headings carry over page breaks; a new heading replaces its own level and resets every lower
    one. The title is the first heading if it is the only heading set in the largest heading size
    (a cover title, not "1. …", "2. …" chapters in the same size), else the PDF's metadata title.
    If the detected outline does not look trustworthy, every segment gets just the title.
    """
    body = _body_size(pages)
    stack: list[tuple[float, str]] = []  # (font size, heading), outermost first
    headings: list[tuple[float, str]] = []  # every heading in document order, wrapped lines merged
    out = []
    for lines in pages:
        segments: list[tuple[str, list[str]]] = []
        prev_heading: _Line | None = None
        caption_block: int | None = None
        for ln in lines:
            if _CAPTION_RE.match(ln.text):
                caption_block = ln.block
            elif caption_block is not None and ln.block != caption_block:
                caption_block = None
            wrapped = (prev_heading is not None and abs(prev_heading.size - ln.size) < 0.5
                       and -0.5 * ln.size <= ln.top - prev_heading.bottom < 0.6 * ln.size)
            # Lines in a caption's block ("Grafik 3: … Umsatz-" / "wachstum im Mittelstand") are caption
            if caption_block is None and _is_heading(ln, body, continuation=wrapped):
                if wrapped:
                    # Heading wrapped over two lines → one heading
                    stack[-1] = (stack[-1][0], _join_wrapped(stack[-1][1], ln.text))
                    headings[-1] = stack[-1]
                else:
                    # Pop the same level and everything below it: "3." must not inherit "2.1"
                    while stack and stack[-1][0] <= ln.size + 0.4:
                        stack.pop()
                    stack.append((ln.size, ln.text))
                    headings.append(stack[-1])
                prev_heading = ln
                segments.append((_header(stack), []))
                continue
            prev_heading = None
            if not segments:
                segments.append((_header(stack), []))
            segments[-1][1].append(ln.text)
        # Consecutive headings leave empty segments behind; keep only those with text
        out.append([(h, "\n".join(t)) for h, t in segments if t])

    title = _doc_title(headings) or fallback_title
    if not _outline_is_confident(pages, headings, title):
        log.info("Heading detection not confident (%d headings on %d pages); using the title only",
                 len(headings), len(pages))
        out = [[(title, text) for _, text in segments] for segments in out]
    return out, title


def _join_wrapped(first: str, second: str) -> str:
    """Re-join a heading wrapped over lines, undoing end-of-line hyphenation ("Re-" + "zession")."""
    if first.endswith("-") and second[:1].islower():
        return first[:-1] + second
    return f"{first} {second}"


# ── PDF outline (bookmarks) ───────────────────────────────────────────────────────────────────
# If the PDF has an outline, it is the author's own section structure and beats any font guess:
# the KfW-Mittelstandspanel sets its chapters in body-size bold, below 14 pt summary headings, so
# font sizes alone would nest every chapter under the last summary heading.
_JUNK_BOOKMARK = re.compile(r"^(neues lesezeichen|new bookmark|untitled|lesezeichen|bookmark)\b", re.IGNORECASE)
_MIN_OUTLINE_ENTRIES = 2


def _clean_bookmark(title: str) -> str:
    # Bookmarks keep the layout's hyphenation: "Re-zessionsjahr" → "Rezessionsjahr" (lower-lower only,
    # so "KfW-ifo" and "Stimmungs- und" stay as they are)
    title = re.sub(r"(?<=[a-zäöüß])-(?=[a-zäöüß])", "", title)
    return re.sub(r"\s+", " ", title).strip()


def _match_key(text: str) -> str:
    return re.sub(r"[^a-zäöüß0-9]", "", text.lower())


def _outline_sections(toc: list, pages: list[list[_Line]], title: str) -> list[list[tuple[str, str]]] | None:
    """Section segments from the PDF outline, or None if it has no usable entries.

    Each bookmark opens a section on its page: at the line where its title is printed (those heading
    lines are consumed), or at the top of the page if the title is not found there.
    """
    entries = [(lvl, _clean_bookmark(t), page) for lvl, t, page, *_ in toc
               if 1 <= page <= len(pages) and t.strip() and not _JUNK_BOOKMARK.match(t.strip())]
    if len(entries) < _MIN_OUTLINE_ENTRIES:
        return None
    top_level = min(lvl for lvl, _, _ in entries)
    by_page: dict[int, list[tuple[int, str]]] = {}
    for lvl, t, page in entries:
        by_page.setdefault(page, []).append((lvl - top_level, t))

    stack: list[tuple[int, str]] = []  # (relative level, title)

    def open_section(level: int, text: str) -> None:
        while stack and stack[-1][0] >= level:  # same level and everything below it ends here
            stack.pop()
        stack.append((level, text))

    def header() -> str:
        parts = [title] if title else []
        parts += [t for _, t in stack][-(_MAX_HEADER_LEVELS - len(parts)):]
        return HEADER_SEP.join(parts)

    out = []
    for page_no, lines in enumerate(pages, start=1):
        pending = list(by_page.get(page_no, []))
        segments: list[tuple[str, list[str]]] = []
        # Bookmarks whose title is not printed on the page open at the top of the page
        keys = {_match_key(t) for _, t in pending}
        printed = {k for k in keys if any(len(_match_key(ln.text)) >= 6 and k.startswith(_match_key(ln.text))
                                          for ln in lines)}
        for level, t in [e for e in pending if _match_key(e[1]) not in printed]:
            open_section(level, t)
        pending = [e for e in pending if _match_key(e[1]) in printed]
        i = 0
        while i < len(lines):
            ln = lines[i]
            key = _match_key(ln.text)
            hit = next((e for e in pending if len(key) >= 6 and _match_key(e[1]).startswith(key)), None)
            if hit is not None:
                pending.remove(hit)
                open_section(*hit)
                # Consume the rest of the printed title (wrapped over several lines)
                seen, target = key, _match_key(hit[1])
                while i + 1 < len(lines) and len(seen) < len(target):
                    nxt = _match_key(lines[i + 1].text)
                    if not nxt or not target.startswith(seen + nxt):
                        break
                    seen += nxt
                    i += 1
                segments.append((header(), []))
                i += 1
                continue
            if not segments:
                segments.append((header(), []))
            segments[-1][1].append(ln.text)
            i += 1
        out.append([(h, "\n".join(t)) for h, t in segments if t])
    return out


def _outline_is_confident(pages: list[list[_Line]], headings: list[tuple[float, str]], title: str) -> bool:
    outline = [h for h in headings if h[1] != title]
    if not outline:
        return False  # nothing beyond the title: the title alone is the honest header
    total_chars = sum(len(ln.text) for lines in pages for ln in lines) or 1
    return (
        len(headings) / max(len(pages), 1) <= _MAX_HEADINGS_PER_PAGE
        and sum(len(h) for _, h in headings) / total_chars <= _MAX_HEADING_CHAR_SHARE
        and len({round(size) for size, _ in headings}) <= _MAX_HEADING_SIZES
    )


def _doc_title(headings: list[tuple[float, str]]) -> str:
    if not headings:
        return ""
    top = max(size for size, _ in headings)
    first_size, first_text = headings[0]
    alone = sum(abs(size - top) < 0.5 for size, _ in headings) == 1
    return first_text if abs(first_size - top) < 0.5 and alone else ""


def _metadata_title(doc) -> str:
    """The PDF's own title field, unless it is an export artefact ("Microsoft Word - x.docx")."""
    title = (doc.metadata or {}).get("title", "").strip()
    if not title or re.search(r"\.(docx?|pptx?|xlsx?|indd|pdf)$|^microsoft |^untitled", title, re.IGNORECASE):
        return ""
    return title


def _header(stack: list[tuple[float, str]]) -> str:
    return HEADER_SEP.join(h for _, h in stack[-_MAX_HEADER_LEVELS:])


def with_header(header: str, text: str) -> str:
    return f"{header}\n\n{text}" if header else text


def retrieval_text(doc: Document) -> str:
    """Chunk text for BM25 and the reranker: the header without the document-title level.

    The title ("… Geschäftsbericht 2025") sits in every chunk of a file, so for keyword scoring and
    the cross-encoder it is noise that pulls every "… 2025?" question towards whatever chunk is
    otherwise closest (eval: q01 dropped from rank 1 to 2). The LLM and the embeddings keep it.
    """
    section, title = doc.metadata.get("section", ""), doc.metadata.get("doc_title", "")
    text = doc.page_content
    if not (section and title and text.startswith(section + "\n\n")):
        return text
    body = text[len(section) + 2:]
    local = section.removeprefix(title).removeprefix(HEADER_SEP) if section.startswith(title) else section
    return with_header(local, body)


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

        pages = [doc.load_page(i) for i in range(doc.page_count)]
        page_lines = _strip_running_lines([_page_lines(p) for p in pages])
        page_sections, doc_title = _sections(page_lines, _metadata_title(doc))
        from_outline = _outline_sections(doc.get_toc(simple=True), page_lines, doc_title)
        if from_outline is not None:
            page_sections = from_outline

        for page_index, page in enumerate(pages):
            if len(_clean("\n".join(ln.text for ln in page_lines[page_index]))) < 20:
                result.empty_pages += 1
                continue
            page_no = page_index + 1  # physical page, counted from 1 (the eval's gold pages use this)
            label = page.get_label() or ""  # printed label ("iv", "12") if the PDF defines labels
            pos = 0
            for header, body in page_sections[page_index]:
                for chunk in splitter.split_text(_clean(body)):
                    result.chunks.append(
                        Document(
                            page_content=with_header(header, chunk),
                            metadata={
                                "source": filename,
                                "page": page_no,
                                "page_label": label,
                                "section": header,
                                "doc_title": doc_title,
                                "file_hash": fhash,
                                "chunk_id": f"{fhash}-p{page_no}-c{pos}",
                            },
                        )
                    )
                    pos += 1

    log.info("Ingested %s: %d pages, %d chunks, %d empty pages",
             filename, result.pages, len(result.chunks), result.empty_pages)
    return result


def ingest_pdf_path(path) -> IngestResult:
    from pathlib import Path

    p = Path(path)
    return ingest_pdf_bytes(p.read_bytes(), p.name)
