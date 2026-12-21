from retrieval import reciprocal_rank_fusion


def test_rrf_rewards_agreement():
    fused = dict(reciprocal_rank_fusion([["a", "b", "c"], ["b", "a", "d"]], k=60))
    assert fused["a"] == fused["b"] > fused["c"] == fused["d"]


def test_rrf_single_list_keeps_order():
    assert [i for i, _ in reciprocal_rank_fusion([["x", "y", "z"]])] == ["x", "y", "z"]


def test_bm25_finds_exact_codes(demo_kb):
    chunks, _ = demo_kb.search("HW-2025-0815", mode="bm25", k=1)
    assert (chunks[0].source, chunks[0].page) == ("Havelwerk_Geschaeftsbericht_2025.pdf", 4)


def test_hybrid_returns_numbered_page_tagged_chunks(demo_kb):
    chunks, timings = demo_kb.search("Homeoffice Pauschale pro Monat", k=3)
    assert [c.n for c in chunks] == [1, 2, 3]
    assert any(c.source.startswith("Havelwerk_Mitarbeiterhandbuch") and c.page == 3 for c in chunks)
    assert "retrieval_ms" in timings


def test_reranker_reorders(make_kb, report):
    kb = make_kb(use_reranker=True)
    kb.add(report)
    chunks, timings = kb.search("Photovoltaikanlage MWp Strombedarfs", k=2)
    assert chunks[0].page == 4
    assert "rerank_ms" in timings


def test_sessions_are_isolated(make_kb, report, handbook):
    a, b = make_kb(), make_kb()
    a.add(report)
    b.add(handbook)
    sources_b = {c.source for c in b.search("Umsatzerlöse EBIT", k=5)[0]}
    assert sources_b == {"Havelwerk_Mitarbeiterhandbuch_2026.pdf"}


def test_same_file_is_not_indexed_twice(make_kb, report):
    kb = make_kb()
    assert kb.add(report) is True
    n = kb.chunk_count
    assert kb.add(report) is False
    assert kb.chunk_count == n
    assert kb.store._collection.count() == n


def test_empty_kb_returns_nothing(make_kb):
    assert make_kb().search("anything") == ([], {})


def test_page_label_display():
    from langchain_core.documents import Document

    from retrieval import RetrievedChunk

    assert RetrievedChunk(Document("x", metadata={"page": 4, "page_label": ""}), 0).page_label == "PDF page 4"
    assert RetrievedChunk(Document("x", metadata={"page": 4}), 0).page_label == "PDF page 4"  # pre-v3.1 chunk
    assert RetrievedChunk(Document("x", metadata={"page": 4, "page_label": "iv"}), 0).page_label == "page iv"
