"""
demo_cache.py — Pre-written answers for the suggested-question buttons on the demo documents.

The buttons are the first thing most visitors click. Serving them from data/demo/cached_answers.json
means they work without an LLM call: no quota used, no rate-limit failure, instant answer.
Citations point at (file, page) of the demo PDFs, so they don't depend on retrieval order; the
sources panel shows the real chunks of those pages from the visitor's knowledge base.
"""

import json
from functools import lru_cache

from config import settings
from retrieval import KnowledgeBase, RetrievedChunk

CACHE_FILE = settings.demo_dir / "cached_answers.json"


@lru_cache(maxsize=1)
def cached_answers() -> dict[str, dict]:
    if not CACHE_FILE.exists():
        return {}
    return json.loads(CACHE_FILE.read_text(encoding="utf-8"))["answers"]


def lookup(question: str, kb: KnowledgeBase) -> tuple[str, list[RetrievedChunk]] | None:
    """(answer, numbered source chunks) if the question is cached and its pages are indexed.

    Returns None when the demo documents are not loaded (e.g. only uploads), so the question
    goes to the LLM like any other.
    """
    entry = cached_answers().get(question)
    if entry is None:
        return None
    chunks = []
    for n, ref in enumerate(entry["sources"], start=1):
        chunk = kb.first_chunk(ref["source"], ref["page"])
        if chunk is None:
            return None
        chunks.append(RetrievedChunk(chunk, score=1.0, n=n))
    return entry["answer"], chunks
