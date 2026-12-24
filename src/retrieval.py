"""
retrieval.py — Session-isolated knowledge base with hybrid search.

Pipeline for one question:

    question ──► vector search (ChromaDB, semantic)  ──┐
             └─► BM25 keyword search (exact terms)   ──┴─► Reciprocal Rank Fusion
                                                            │
                                         optional cross-encoder rerank ◄─┘
                                                            │
                                                    top-k chunks with page numbers

Why hybrid? Embeddings are great at meaning ("Mitarbeiterzahl" ≈ "how many employees")
but weak at exact tokens like invoice numbers, product codes or "§ 14 UStG".
BM25 is the opposite. Fusing both is the standard production fix.

Why per-session collections? v2 wrote every upload into ONE shared on-disk collection,
so on a public deployment user A's PDF could appear in user B's answers.
Each KnowledgeBase now owns a private in-memory collection that dies with the session.
"""

import logging
import re
import time
import uuid
from dataclasses import dataclass
from functools import lru_cache

import sqlite_compat  # noqa: F401  (must run before chromadb is imported)

# isort: split
import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from rank_bm25 import BM25Okapi

from config import settings
from ingest import IngestResult, retrieval_text

log = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)  # \w covers umlauts and ß


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text)]


@lru_cache(maxsize=1)
def default_embeddings() -> Embeddings:
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


@lru_cache(maxsize=1)
def default_reranker():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(settings.reranker_model, max_length=512, device="cpu")


@lru_cache(maxsize=1)
def _chroma_client():
    # One in-memory client per process; isolation comes from per-session collections
    return chromadb.EphemeralClient()


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """Merge several ranked ID lists. An item ranked high by ANY retriever floats up.

    score(id) = Σ 1 / (k + rank)   — rank starts at 1
    """
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)


@dataclass
class RetrievedChunk:
    doc: Document
    score: float
    n: int = 0  # citation number shown to the LLM and the user: [1], [2], ...

    @property
    def source(self) -> str:
        return self.doc.metadata.get("source", "unknown")

    @property
    def page(self):
        """Physical page number (1-based). The eval's gold pages use this."""
        return self.doc.metadata.get("page", "?")

    @property
    def page_label(self) -> str:
        """What humans should see: the printed page label if the PDF defines one, else "PDF page N"."""
        printed = self.doc.metadata.get("page_label")
        return f"page {printed}" if printed else f"PDF page {self.page}"


class KnowledgeBase:
    """All documents of ONE user session."""

    def __init__(self, embeddings: Embeddings | None = None, reranker=None, use_reranker: bool | None = None):
        self.embeddings = embeddings or default_embeddings()
        self._reranker = reranker
        self.use_reranker = settings.reranker_enabled if use_reranker is None else use_reranker
        self.collection_name = f"session-{uuid.uuid4().hex}"
        self.store = Chroma(
            collection_name=self.collection_name,
            embedding_function=self.embeddings,
            client=_chroma_client(),
            collection_metadata={"hnsw:space": "cosine"},
        )
        self.files: dict[str, IngestResult] = {}  # file_hash → result
        self._docs: dict[str, Document] = {}       # chunk_id → Document
        self._bm25: BM25Okapi | None = None
        self._bm25_ids: list[str] = []

    # ── Writing ────────────────────────────────────────────────────────────────
    def add(self, result: IngestResult) -> bool:
        """Index one ingested file. Returns False if it was already indexed."""
        if result.file_hash in self.files:
            return False
        if result.chunks:
            ids = [d.metadata["chunk_id"] for d in result.chunks]
            self.store.add_documents(result.chunks, ids=ids)
            for d in result.chunks:
                self._docs[d.metadata["chunk_id"]] = d
            self._rebuild_bm25()
        self.files[result.file_hash] = result
        return True

    def _rebuild_bm25(self) -> None:
        self._bm25_ids = list(self._docs)
        corpus = [tokenize(retrieval_text(self._docs[i])) for i in self._bm25_ids]
        self._bm25 = BM25Okapi(corpus) if corpus else None

    def close(self) -> None:
        try:
            _chroma_client().delete_collection(self.collection_name)
        except Exception:  # already gone
            pass

    @property
    def chunk_count(self) -> int:
        return len(self._docs)

    @property
    def is_empty(self) -> bool:
        return not self._docs

    def first_chunk(self, source: str, page: int) -> Document | None:
        """First indexed chunk of a file's physical page (used by the cached demo answers)."""
        return next((d for d in self._docs.values()
                     if d.metadata.get("source") == source and d.metadata.get("page") == page), None)

    # ── Reading ────────────────────────────────────────────────────────────────
    def _vector_ids(self, query: str, n: int) -> list[str]:
        hits = self.store.similarity_search(query, k=min(n, self.chunk_count))
        return [h.metadata["chunk_id"] for h in hits]

    def _bm25_ids_for(self, query: str, n: int) -> list[str]:
        if self._bm25 is None:
            return []
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [self._bm25_ids[i] for i in ranked[:n] if scores[i] > 0]

    def _rerank(self, query: str, chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
        try:
            model = self._reranker or default_reranker()
            scores = model.predict([(query, retrieval_text(c.doc)) for c in chunks])
        except Exception as exc:  # model download failed, OOM, ... → degrade gracefully
            log.warning("Reranker unavailable, using fused order: %s", exc)
            return chunks
        for c, s in zip(chunks, scores, strict=True):
            c.score = float(s)
        return sorted(chunks, key=lambda c: c.score, reverse=True)

    def search(self, query: str, mode: str = "hybrid", k: int | None = None) -> tuple[list[RetrievedChunk], dict]:
        """Return the top-k chunks plus timing info.

        mode: "vector" | "bm25" | "hybrid" (used by the eval script to compare strategies)
        """
        k = k or settings.final_k
        timings: dict[str, float] = {}
        if self.is_empty or not query.strip():
            return [], timings

        n = settings.candidates_per_retriever
        t0 = time.perf_counter()
        rankings = []
        if mode in ("vector", "hybrid"):
            rankings.append(self._vector_ids(query, n))
        if mode in ("bm25", "hybrid"):
            rankings.append(self._bm25_ids_for(query, n))
        fused = reciprocal_rank_fusion(rankings, k=settings.rrf_k)
        timings["retrieval_ms"] = (time.perf_counter() - t0) * 1000

        pool = settings.rerank_pool if self.use_reranker else k
        chunks = [RetrievedChunk(self._docs[i], s) for i, s in fused[:pool]]

        if self.use_reranker and len(chunks) > 1:
            t1 = time.perf_counter()
            chunks = self._rerank(query, chunks)
            timings["rerank_ms"] = (time.perf_counter() - t1) * 1000

        chunks = chunks[:k]
        for i, c in enumerate(chunks, start=1):
            c.n = i
        return chunks, timings
