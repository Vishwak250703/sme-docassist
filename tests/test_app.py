"""End-to-end UI smoke test: load demo docs, ask a question, check answer + sources render."""

from pathlib import Path

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from streamlit.testing.v1 import AppTest

import rag
import retrieval
from conftest import HashEmbeddings, OverlapReranker

APP = str(Path(__file__).resolve().parent.parent / "src" / "app.py")


class CountingReranker(OverlapReranker):
    calls = 0

    def predict(self, pairs):
        CountingReranker.calls += 1
        return super().predict(pairs)


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setattr(retrieval, "default_embeddings", lambda: HashEmbeddings())
    monkeypatch.setattr(retrieval, "default_reranker", lambda: CountingReranker())
    monkeypatch.setattr(rag, "get_llm", lambda *a, **k: FakeListChatModel(
        responses=["Die Umsatzerlöse betrugen 48,6 Mio. € [1]."]))
    return AppTest.from_file(APP, default_timeout=60)


def test_empty_state_prompts_for_documents(app):
    app.run()
    assert not app.exception
    assert any("Load the demo documents" in i.value for i in app.info)


def test_demo_question_flow(app):
    app.run()
    next(b for b in app.sidebar.button if "demo" in b.label.lower()).click().run()
    assert not app.exception
    assert any("Havelwerk_Geschaeftsbericht_2025.pdf" in m.value for m in app.sidebar.markdown)

    app.chat_input[0].set_value("Wie hoch war der Umsatz 2025?").run()
    assert not app.exception
    texts = " ".join(m.value for m in app.markdown)
    assert "48,6 Mio. €" in texts
    assert any("Sources" in e.label for e in app.expander)


def _ask(app, question="Wie hoch war der Umsatz 2025?"):
    app.run()
    next(b for b in app.sidebar.button if "demo" in b.label.lower()).click().run()
    app.chat_input[0].set_value(question).run()
    assert not app.exception
    return next(e for e in app.expander if "Sources" in e.label)


def test_reranker_is_warmed_up_at_startup(app):
    import streamlit as st

    st.cache_resource.clear()  # earlier tests in this process already warmed it
    CountingReranker.calls = 0
    app.run()  # empty state: no documents, no question yet
    assert not app.exception
    assert CountingReranker.calls == 1


def test_sources_open_by_default_with_linked_citations(app):
    sources = _ask(app)
    assert sources.proto.expanded is True
    entries = " ".join(m.value for m in sources.markdown)
    assert "Havelwerk_Geschaeftsbericht_2025.pdf — PDF page" in entries
    # [1] in the answer links to the anchor of source entry [1] of this message (index 1)
    answer = " ".join(m.value for m in app.markdown if "48,6" in m.value)
    assert "[\\[1\\]](#src-1-1)" in answer
    assert '<span id="src-1-1" style="scroll-margin-top: 70px"></span>' in entries
    assert all(c.value for c in sources.caption)  # snippets are shown


def test_sources_panel_state_survives_reruns(app):
    _ask(app)
    app.session_state["sources-1"] = False  # the user collapses the panel
    app.run()
    app.run()
    sources = next(e for e in app.expander if "Sources" in e.label)
    assert sources.proto.expanded is False
    # A new question does not reopen the old panel, and its own panel starts open
    app.chat_input[0].set_value("Wie viele Tage Homeoffice sind erlaubt?").run()
    panels = [e for e in app.expander if "Sources" in e.label]
    assert [p.proto.expanded for p in panels] == [False, True]
