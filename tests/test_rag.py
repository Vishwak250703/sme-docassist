from langchain_core.language_models.fake_chat_models import FakeListChatModel

import rag


def test_citation_parsing():
    assert rag.cited_numbers("Umsatz 48,6 Mio. € [1], EBIT 5,2 Mio. € [1][3].") == {1, 3}
    assert rag.cited_numbers("no citations") == set()


def test_refusal_detection():
    assert rag.is_refusal(rag.NOT_FOUND_DE)
    assert rag.is_refusal(" This information is not available in the documents ")
    assert not rag.is_refusal("Der Umsatz betrug 48,6 Mio. € [1].")


def test_context_contains_file_and_page(demo_kb):
    chunks, _ = demo_kb.search("Kernarbeitszeit", k=2)
    ctx = rag.format_context(chunks)
    assert "[1] (" in ctx and "page" in ctx


def test_answer_uses_single_retrieval(demo_kb):
    llm = FakeListChatModel(responses=["Die Kernarbeitszeit beginnt um 9:30 Uhr [1]."])
    out = rag.answer("Wann beginnt die Kernarbeitszeit?", demo_kb, llm)
    assert out["cited"] == [1]
    assert out["chunks"][0].n == 1
    assert out["standalone_question"] == "Wann beginnt die Kernarbeitszeit?"  # no history → no rewrite


def test_follow_up_is_condensed(demo_kb):
    # First response = rewritten question, second = answer
    llm = FakeListChatModel(responses=["Wie hoch war das EBIT 2024?", "4,1 Mio. € [1]."])
    history = [{"role": "user", "content": "Wie hoch war das EBIT 2025?"},
               {"role": "assistant", "content": "5,2 Mio. € [1]."}]
    out = rag.answer("und 2024?", demo_kb, llm, history)
    assert out["standalone_question"] == "Wie hoch war das EBIT 2024?"


def test_condense_failure_falls_back_to_raw_question():
    class Broken(FakeListChatModel):
        def _call(self, *a, **k):
            raise RuntimeError("rate limited")

    q = rag.condense_question("und 2024?", [{"role": "user", "content": "x"}], Broken(responses=["-"]))
    assert q == "und 2024?"


def test_no_documents_refuses_without_llm_call(make_kb):
    llm = FakeListChatModel(responses=[])  # would raise if called
    out = rag.answer("Wie hoch war der Umsatz?", make_kb(), llm)
    assert out["answer"] == rag.NOT_FOUND_DE


def test_missing_api_key_gives_clear_error(monkeypatch):
    import pytest

    monkeypatch.setattr(rag, "settings", type("S", (), {"groq_api_key": ""})())
    with pytest.raises(EnvironmentError, match="GROQ_API_KEY"):
        rag.get_llm()
