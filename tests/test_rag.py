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


def test_reasoning_kwargs_per_model_family():
    # gpt-oss: configured effort, reasoning text hidden so it never leaks into answers/citations
    assert rag.reasoning_kwargs("openai/gpt-oss-120b") == {
        "reasoning_format": "hidden", "reasoning_effort": rag.settings.llm_reasoning_effort}
    # qwen3 (judge): hidden reasoning, but no effort (its accepted values differ)
    assert rag.reasoning_kwargs("qwen/qwen3.8-27b") == {"reasoning_format": "hidden"}
    # non-reasoning models reject these parameters
    assert rag.reasoning_kwargs("llama-3.1-8b-instant") == {}


def test_citation_parser_accepts_lenticular_brackets():
    # gpt-oss sometimes emits 【n】 (optionally 【n†...】); UI links must still work
    assert rag.cited_numbers("Die Schweiz war der größte Auslandsmarkt【1】.") == {1}
    assert rag.cited_numbers("A [2] and B【3†L4-L9】") == {2, 3}
    assert rag.cited_numbers("【x】 [ 1 ]") == set()


def test_stream_converts_lenticular_citations(demo_kb):
    # FakeListChatModel streams one character per token: proves the conversion is chunk-safe
    llm = FakeListChatModel(responses=["Die Kernarbeitszeit beginnt um 9:30 Uhr【1】."])
    out = rag.answer("Wann beginnt die Kernarbeitszeit?", demo_kb, llm)
    assert out["answer"] == "Die Kernarbeitszeit beginnt um 9:30 Uhr[1]."
    assert out["cited"] == [1]


def test_detect_language():
    assert rag.detect_language("Die Schweiz war der größte Auslandsmarkt [1].") == "de"
    assert rag.detect_language("Switzerland was the largest export market [1].") == "en"
    # German proper names in an English answer must not flip the result
    assert rag.detect_language("The auditor was Spree Treuhand AG Wirtschaftsprüfungsgesellschaft [1].") == "en"
    assert rag.detect_language(rag.NOT_FOUND_DE) == "de"
    assert rag.detect_language(rag.NOT_FOUND_EN) == "en"
    assert rag.detect_language("6,8 Mio. € [1]") is None


def test_question_language_is_decided_in_code():
    assert rag.question_language("Who is the managing director of Havelwerk?") == "en"
    assert rag.question_language("Which was the largest export market?") == "en"
    assert rag.question_language("Wie hoch waren die Umsatzerlöse im Jahr 2025?") == "de"
    assert rag.question_language("Was regelt die Richtlinie RL-HR-017?") == "de"
    assert rag.question_language("Größter Exportmarkt?") == "de"  # no function words → umlaut fallback


def test_answer_language_line_sits_after_sources_next_to_question():
    msgs = rag.ANSWER_PROMPT.format_messages(context="[1] (a.pdf, page 1)\nText", question="Q?", language="English")
    human = msgs[-1].content
    assert human.index("Sources:") < human.index("Question: Q?") < human.index("Answer language: English")
    assert human.rstrip().endswith("Answer language: English")


def test_no_chunks_refusal_follows_question_language():
    empty = rag.PreparedQuery("Who is the CEO?", "Who is the CEO?", chunks=[])
    assert "".join(rag.stream_answer(empty, llm=None)) == rag.NOT_FOUND_EN
    empty_de = rag.PreparedQuery("Wer ist der Geschäftsführer?", "Wer ist der Geschäftsführer?", chunks=[])
    assert "".join(rag.stream_answer(empty_de, llm=None)) == rag.NOT_FOUND_DE


def test_acronyms_do_not_decide_language():
    # q20 regression: "IT" in "IT-Support" was counted as English "it" → English answer to a German question
    assert rag.question_language("Unter welcher Durchwahl erreicht man den IT-Support?") == "de"
    assert rag.detect_language("IT HR EBIT") is None


def test_question_language_matches_every_golden_question():
    # Offline, no LLM calls: the golden set's expected_language is the ground truth
    import json
    from pathlib import Path

    golden = json.loads((Path(__file__).resolve().parent.parent / "eval" / "golden_set.json").read_text("utf-8"))
    wrong = [(g["id"], g["question"]) for g in golden if rag.question_language(g["question"]) != g["expected_language"]]
    assert wrong == []


def test_prompt_asks_for_scope_and_overall_figure():
    system = rag.ANSWER_PROMPT.format_messages(context="c", question="q", language="English")[0].content
    assert "If a figure applies only to a segment, group or year, state that scope" in system
    assert "give the overall one and mention the scope of the other" in system


def test_context_labels_pdf_pages(demo_kb):
    chunks, _ = demo_kb.search("Exportanteil", k=1)
    assert f"({chunks[0].source}, PDF page {chunks[0].page})" in rag.format_context(chunks)


def test_link_citations():
    linked = rag.link_citations("A [1], B [1][3], C [9]【2】.", "src-4", {1, 2, 3})
    assert linked == ("A [\\[1\\]](#src-4-1), B [\\[1\\]](#src-4-1)[\\[3\\]](#src-4-3), "
                      "C [9][\\[2\\]](#src-4-2).")  # [9] is not a retrieved source → left as text
    assert rag.link_citations(linked, "src-4", {1, 2, 3}) == linked  # idempotent


def test_llm_limit_kind():
    import groq
    import httpx

    def err(status, msg):
        resp = httpx.Response(status, request=httpx.Request("POST", "https://api.groq.com"))
        return {429: groq.RateLimitError, 401: groq.AuthenticationError}[status](msg, response=resp, body=None)

    assert rag.llm_limit_kind(err(429, "Rate limit reached on tokens per day (TPD)")) == "daily"
    assert rag.llm_limit_kind(err(429, "Rate limit reached on requests per minute (RPM)")) == "rate"
    assert rag.llm_limit_kind(err(401, "Invalid API Key")) == "auth"
    try:  # wrapped by another layer
        raise RuntimeError("chain failed") from err(429, "tokens per minute")
    except RuntimeError as wrapped:
        assert rag.llm_limit_kind(wrapped) == "rate"
    assert rag.llm_limit_kind(ValueError("bad input")) is None


def test_get_llm_uses_visitor_key(monkeypatch):
    import dataclasses

    monkeypatch.setattr(rag, "settings", dataclasses.replace(rag.settings, groq_api_key=""))
    llm = rag.get_llm(api_key="  gsk_visitor  ", fallback=False)
    assert llm.groq_api_key.get_secret_value() == "gsk_visitor"
    assert "gsk_visitor" not in repr(llm)  # SecretStr: not exposed in repr/logs
