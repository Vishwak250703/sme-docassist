"""Shared fixtures. Tests run fully offline: no Groq key, no model downloads."""

import hashlib
import math
from pathlib import Path

import pytest
from langchain_core.embeddings import Embeddings

from ingest import ingest_pdf_path
from retrieval import KnowledgeBase, tokenize

DEMO_DIR = Path(__file__).resolve().parent.parent / "data" / "demo"


class HashEmbeddings(Embeddings):
    """Deterministic bag-of-words embeddings — good enough to test the plumbing."""

    dim = 512

    def _embed(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for tok in tokenize(text):
            v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % self.dim] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts):
        return [self._embed(t) for t in texts]

    def embed_query(self, text):
        return self._embed(text)


class OverlapReranker:
    """Fake cross-encoder: score = number of shared tokens."""

    def predict(self, pairs):
        return [len(set(tokenize(q)) & set(tokenize(d))) for q, d in pairs]


@pytest.fixture
def report():
    return ingest_pdf_path(DEMO_DIR / "Havelwerk_Geschaeftsbericht_2025.pdf")


@pytest.fixture
def handbook():
    return ingest_pdf_path(DEMO_DIR / "Havelwerk_Mitarbeiterhandbuch_2026.pdf")


@pytest.fixture
def make_kb():
    created = []

    def _make(use_reranker=False):
        kb = KnowledgeBase(embeddings=HashEmbeddings(), reranker=OverlapReranker(), use_reranker=use_reranker)
        created.append(kb)
        return kb

    yield _make
    for kb in created:
        kb.close()


@pytest.fixture
def demo_kb(make_kb, report, handbook):
    kb = make_kb()
    kb.add(report)
    kb.add(handbook)
    return kb
