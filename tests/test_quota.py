"""Public-demo quota guard: question cap, own Groq key, friendly limit errors, cached demo answers."""

import dataclasses
import logging
from pathlib import Path

import groq
import httpx
import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from streamlit.testing.v1 import AppTest

import config
import rag
import retrieval
from conftest import HashEmbeddings, OverlapReranker

APP = str(Path(__file__).resolve().parent.parent / "src" / "app.py")
SECRET = "gsk_test_SECRET_do_not_log_123"


def groq_error(status: int, message: str) -> Exception:
    response = httpx.Response(status, request=httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions"))
    cls = {429: groq.RateLimitError, 401: groq.AuthenticationError}[status]
    return cls(message, response=response, body=None)


class FailingLLM(FakeListChatModel):
    error: Exception | None = None

    def _call(self, *a, **k):
        raise self.error

    def _stream(self, *a, **k):
        raise self.error


class Calls(list):
    """get_llm kwargs per call, plus .state["error"] to make the next model fail."""

    state: dict


@pytest.fixture
def llm_calls(monkeypatch):
    """Records every get_llm call; answers with a fixed cited sentence unless .error is set."""
    calls = Calls()
    state = {"error": None}

    def fake_get_llm(*args, **kwargs):
        calls.append(kwargs)
        if state["error"] is not None:
            return FailingLLM(responses=["-"], error=state["error"])
        return FakeListChatModel(responses=["Die Umsatzerlöse betrugen 48,6 Mio. € [1]."] * 20)

    monkeypatch.setattr(rag, "get_llm", fake_get_llm)
    calls.state = state
    return calls


@pytest.fixture
def make_app(monkeypatch, llm_calls):
    monkeypatch.setattr(retrieval, "default_embeddings", lambda: HashEmbeddings())
    monkeypatch.setattr(retrieval, "default_reranker", lambda: OverlapReranker())

    def _make(cap: int = 5) -> AppTest:
        monkeypatch.setattr(config, "settings", dataclasses.replace(config.settings, max_questions_per_session=cap))
        app = AppTest.from_file(APP, default_timeout=60)
        app.run()
        next(b for b in app.sidebar.button if "demo" in b.label.lower()).click().run()
        assert not app.exception
        return app

    return _make


def ask(app: AppTest, question: str = "Wie hoch ist die EBIT-Marge?") -> AppTest:
    app.chat_input[0].set_value(question).run()
    assert not app.exception
    return app


def texts(app: AppTest) -> str:
    parts = [e.value for kind in ("markdown", "caption", "info", "warning", "error", "success")
             for e in getattr(app, kind)]
    return "\n".join(str(p) for p in parts)


# ── (a) per-session question cap ───────────────────────────────────────────────
def test_cap_reached_shows_friendly_message_and_blocks_llm(make_app, llm_calls):
    app = make_app(cap=2)
    ask(app)
    ask(app, "Wie hoch war das EBIT?")
    assert app.session_state["questions_asked"] == 2
    assert len(llm_calls) == 2
    assert any("You've used all 2 demo questions" in i.value for i in app.info)
    assert app.chat_input[0].proto.disabled
    assert "Demo questions left in this session: 0 of 2" in texts(app)


def test_reset_does_not_refill_the_quota(make_app):
    app = make_app(cap=1)
    ask(app)
    next(b for b in app.sidebar.button if "Reset" in b.label).click().run()
    assert app.session_state["questions_asked"] == 1
    assert app.session_state["messages"] == []


def test_cap_defaults_to_five(monkeypatch):
    monkeypatch.delenv("MAX_QUESTIONS_PER_SESSION", raising=False)
    assert config.Settings().max_questions_per_session == 5


# ── (b) own Groq key ───────────────────────────────────────────────────────────
def test_own_key_lifts_cap_and_is_passed_to_groq_only(make_app, llm_calls, caplog):
    caplog.set_level(logging.DEBUG)
    app = make_app(cap=1)
    ask(app)
    assert app.chat_input[0].proto.disabled
    app.text_input(key="user_groq_key").input(SECRET).run()
    assert not app.chat_input[0].proto.disabled
    ask(app, "Wie hoch war das EBIT?")
    assert llm_calls[-1]["api_key"] == SECRET
    assert llm_calls[0]["api_key"] is None  # the shared key is used without an own key
    assert app.session_state["questions_asked"] == 1  # own-key questions don't use the demo quota
    assert SECRET not in texts(app)
    assert SECRET not in caplog.text


def test_own_key_is_dropped_on_reset(make_app):
    app = make_app()
    app.text_input(key="user_groq_key").input(SECRET).run()
    next(b for b in app.sidebar.button if "Reset" in b.label).click().run()
    assert app.text_input(key="user_groq_key").value == ""


def test_own_key_never_logged_even_on_unexpected_error(make_app, llm_calls, caplog):
    caplog.set_level(logging.DEBUG)
    llm_calls.state["error"] = RuntimeError(f"upstream echoed the key {SECRET}")
    app = make_app()
    app.text_input(key="user_groq_key").input(SECRET).run()
    ask(app)
    assert any("Something went wrong" in e.value for e in app.error)
    assert SECRET not in texts(app)
    assert SECRET not in caplog.text


# ── (c) friendly rate-limit / daily-limit messages ─────────────────────────────
@pytest.mark.parametrize(("message", "expected"), [
    ("Rate limit reached for model `openai/gpt-oss-120b` on tokens per day (TPD): Limit 200000", "Demo limit reached"),
    ("Rate limit reached for model `openai/gpt-oss-120b` on tokens per minute (TPM): Limit 8000", "rate limit"),
])
def test_groq_limits_show_friendly_message_not_a_crash(make_app, llm_calls, message, expected):
    llm_calls.state["error"] = groq_error(429, message)
    app = make_app()
    ask(app)
    assert not app.error  # no "Something went wrong" / traceback text
    warning = " ".join(w.value for w in app.warning)
    assert expected in warning and "own Groq key" in warning
    assert app.session_state["questions_asked"] == 0  # a failed question doesn't use the quota


def test_limit_on_own_key_says_so(make_app, llm_calls):
    llm_calls.state["error"] = groq_error(429, "Rate limit reached ... tokens per day (TPD)")
    app = make_app()
    app.text_input(key="user_groq_key").input(SECRET).run()
    ask(app)
    assert any("Your Groq key has used up its daily quota" in w.value for w in app.warning)


def test_rejected_own_key_is_explained(make_app, llm_calls):
    llm_calls.state["error"] = groq_error(401, "Invalid API Key")
    app = make_app()
    app.text_input(key="user_groq_key").input(SECRET).run()
    ask(app)
    assert any("Groq rejected this key" in w.value for w in app.warning)


# ── (d) cached answers for the suggested-question buttons ──────────────────────
def test_suggested_question_uses_cached_answer_without_llm(make_app, llm_calls):
    app = make_app(cap=1)
    next(b for b in app.button if b.label == "Wie hoch war der Umsatz 2025?").click().run()
    assert not app.exception
    assert llm_calls == []
    assert app.session_state["questions_asked"] == 0
    body = texts(app)
    assert "48,6 Mio. €" in body and "cached demo answer" in body
    sources = next(e for e in app.expander if "Sources" in e.label)
    assert "Havelwerk_Geschaeftsbericht_2025.pdf — PDF page 2" in " ".join(m.value for m in sources.markdown)
    app.run()  # the cached answer stays in the chat history on rerun
    assert "48,6 Mio. €" in texts(app)
