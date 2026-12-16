"""End-to-end UI smoke test: load demo docs, ask a question, check answer + sources render."""

from pathlib import Path

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from streamlit.testing.v1 import AppTest

import rag
import retrieval
from conftest import HashEmbeddings, OverlapReranker

APP = str(Path(__file__).resolve().parent.parent / "src" / "app.py")


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setattr(retrieval, "default_embeddings", lambda: HashEmbeddings())
    monkeypatch.setattr(retrieval, "default_reranker", lambda: OverlapReranker())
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
