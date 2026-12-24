"""
app.py — Streamlit UI for SMEDocAssist (single app, replaces app.py v1 + app_v2.py).

Run:  streamlit run src/app.py
"""

import html
import logging
import time

import streamlit as st

import demo_cache
from config import settings
from ingest import IngestionError, file_hash, ingest_pdf_bytes, ingest_pdf_path
from rag import (
    cited_numbers,
    get_llm,
    is_refusal,
    link_citations,
    llm_limit_kind,
    prepare,
    source_anchor,
    stream_answer,
)
from retrieval import KnowledgeBase, default_embeddings, default_reranker

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

st.set_page_config(page_title="SMEDocAssist", page_icon="📄", layout="wide")

DEMO_QUESTIONS = [
    "Wie hoch war der Umsatz 2025?",
    "Which segment generated the most revenue?",
    "Wie viele Tage Homeoffice sind erlaubt?",
    "Was ist die Projektnummer des neuen Bearbeitungszentrums?",
]


# ── Cached heavy resources (shared, read-only) ─────────────────────────────────
@st.cache_resource(show_spinner="Loading multilingual embedding model…")
def embeddings():
    return default_embeddings()


@st.cache_resource(show_spinner="Loading reranking model…")
def warm_reranker() -> bool:
    """Load the cross-encoder once per process and run one dummy prediction.

    The first predict() call pays for lazy initialisation (weights to device, tokenizer, kernels);
    doing it at startup keeps that cost out of the user's first question.
    """
    try:
        default_reranker().predict([("warm-up", "warm-up")])
        return True
    except Exception as exc:  # the KB falls back to the fused order if the reranker is unavailable
        logging.warning("Reranker warm-up failed: %s", exc)
        return False


@st.cache_resource(show_spinner=False)
def demo_files():
    return [ingest_pdf_path(p) for p in sorted(settings.demo_dir.glob("*.pdf"))]


# ── Per-session state ──────────────────────────────────────────────────────────
def kb() -> KnowledgeBase:
    if "kb" not in st.session_state:
        st.session_state.kb = KnowledgeBase(embeddings=embeddings())
    return st.session_state.kb


def reset_session() -> None:
    if "kb" in st.session_state:
        st.session_state.kb.close()
    # questions_asked survives a reset on purpose: resetting must not refill the demo quota.
    # The visitor's own key is dropped, so nothing of theirs outlives the reset.
    for key in ("kb", "messages", "sources_open", "user_groq_key"):
        st.session_state.pop(key, None)
    # A new widget key is the only way to clear Streamlit's file uploader
    st.session_state.uploader_key = st.session_state.get("uploader_key", 0) + 1


st.session_state.setdefault("messages", [])
st.session_state.setdefault("questions_asked", 0)
st.session_state.setdefault("uploader_key", 0)
# message index → is its sources panel open? Kept outside the widget state, which Streamlit
# drops whenever a run does not render the widget.
st.session_state.setdefault("sources_open", {})

if settings.reranker_enabled:
    warm_reranker()


def own_key() -> str:
    """The visitor's own Groq key, if they entered one. Lives only in session_state."""
    return (st.session_state.get("user_groq_key") or "").strip()


def quota_reached() -> bool:
    return not own_key() and st.session_state.questions_asked >= settings.max_questions_per_session


def redact(text: str) -> str:
    key = own_key()
    return text.replace(key, "***") if key else text


QUOTA_MESSAGE = (
    "🙂 You've used all {n} demo questions for this session. To keep going, add your own free "
    "Groq key in the sidebar (console.groq.com). It stays in this browser session only."
)
LIMIT_MESSAGES = {
    "rate": "⏳ The demo has hit its Groq rate limit. Try again in a minute, or use your own Groq key "
            "in the sidebar.",
    "daily": "⏳ Demo limit reached: the shared Groq key has used up its daily quota. Try again later "
             "(the quota resets daily), or use your own Groq key in the sidebar.",
    "auth": "🔑 The demo's Groq key was rejected. Please try again later.",
}
OWN_KEY_MESSAGES = {
    "rate": "⏳ Your Groq key has hit its rate limit. Try again in a minute.",
    "daily": "⏳ Your Groq key has used up its daily quota. Try again later.",
    "auth": "🔑 Groq rejected this key. Check it in the sidebar (it should start with gsk_).",
}


def add_files(results) -> None:
    added = 0
    for r in results:
        if r.looks_scanned:
            st.warning(f"**{r.filename}** looks like a scanned PDF (no text layer on most pages). "
                       "OCR is not supported yet, so answers may be incomplete.")
        if kb().add(r):
            added += 1
    if added:
        st.toast(f"Indexed {added} document(s)")


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("📄 SMEDocAssist")
    st.caption("Ask questions about German business documents — in German or English. "
               "Every answer cites file and page.")

    if st.button("✨ Load demo documents", use_container_width=True,
                 help="Fictional annual report + employee handbook of 'Havelwerk GmbH'"):
        with st.spinner("Indexing demo documents…"):
            add_files(demo_files())

    uploads = st.file_uploader(
        f"Or upload your own PDFs (max {settings.max_files}, {settings.max_file_mb} MB each)",
        type=["pdf"], accept_multiple_files=True, key=f"uploader-{st.session_state.uploader_key}",
    )
    if uploads:
        # Streamlit re-runs this script on every click; skip files that are already indexed
        new = [u for u in uploads[: settings.max_files] if file_hash(u.getvalue()) not in kb().files]
        if len(uploads) > settings.max_files:
            st.warning(f"Only the first {settings.max_files} files are used.")
        if new:
            results = []
            with st.spinner("Reading and embedding PDFs…"):
                for u in new:
                    try:
                        results.append(ingest_pdf_bytes(u.getvalue(), u.name))
                    except IngestionError as exc:
                        st.error(str(exc))
                add_files(results)

    if kb().files:
        st.subheader("Indexed documents")
        for r in kb().files.values():
            st.markdown(f"- **{r.filename}** · {r.pages} pages · {len(r.chunks)} chunks")

    st.divider()
    st.text_input(
        "Use your own Groq key (optional)", type="password", key="user_groq_key", placeholder="gsk_…",
        help="Kept only in this browser session's memory: never stored, logged or sent anywhere but Groq. "
             "With your own key the demo question limit doesn't apply. Free keys: console.groq.com",
    )
    if not own_key():
        left = max(settings.max_questions_per_session - st.session_state.questions_asked, 0)
        st.caption(f"Demo questions left in this session: {left} of {settings.max_questions_per_session}")
    use_rr = st.toggle("Cross-encoder reranking", value=kb().use_reranker,
                       help="More precise ranking of the retrieved passages; adds ~0.3–1 s per question.")
    kb().use_reranker = use_rr

    if st.button("🗑️ Reset session", use_container_width=True):
        reset_session()
        st.rerun()

    with st.expander("How it works"):
        st.markdown(
            "1. PDFs are split into page-tagged chunks\n"
            "2. **Hybrid search**: semantic vectors (ChromaDB) + BM25 keywords, fused with RRF\n"
            "3. Optional multilingual **cross-encoder reranking**\n"
            "4. **gpt-oss-120b** (Groq) answers only from the top passages and cites them `[n]`\n"
            "5. Follow-up questions are rewritten using chat history\n\n"
            "Your documents live only in this browser session and are deleted on reset."
        )

# ── Main area ──────────────────────────────────────────────────────────────────
if kb().is_empty:
    st.markdown("## Ask your documents anything")
    st.info("👈 Load the demo documents or upload a PDF to start.")
    st.stop()


def anchor_prefix(msg_idx: int) -> str:
    return f"src-{msg_idx}"


def answer_markdown(text: str, chunks, msg_idx: int) -> str:
    """Answer text with every [n] turned into a link to its entry in the sources panel."""
    return link_citations(text, anchor_prefix(msg_idx), {c.n for c in chunks})


def _remember_sources_state(msg_idx: int, key: str) -> None:
    st.session_state.sources_open[msg_idx] = bool(st.session_state[key])


def render_sources(chunks, cited: set[int], msg_idx: int) -> None:
    """Cited sources first, open by default; the open/closed state survives reruns."""
    ordered = sorted(chunks, key=lambda c: (c.n not in cited, c.n))
    key = f"sources-{msg_idx}"
    with st.expander(f"📚 Sources ({len(cited) or len(chunks)} cited)",
                     expanded=st.session_state.sources_open.get(msg_idx, True),
                     key=key, on_change=_remember_sources_state, args=(msg_idx, key)):
        for c in ordered:
            mark = "✅" if c.n in cited else "▫️"
            # The empty span is the target of the [n] links in the answer. Only our own id and the
            # escaped file name go through unsafe HTML; document text below is rendered normally.
            st.markdown(
                # scroll-margin-top keeps the entry clear of Streamlit's sticky header when a link jumps
                f'<span id="{source_anchor(anchor_prefix(msg_idx), c.n)}" style="scroll-margin-top: 70px"></span>'
                f"{mark} **[{c.n}] {html.escape(c.source)} — {c.page_label}**",
                unsafe_allow_html=True,
            )
            st.caption(c.doc.page_content[:600] + ("…" if len(c.doc.page_content) > 600 else ""))


for i, m in enumerate(st.session_state.messages):
    with st.chat_message(m["role"]):
        if m.get("chunks"):
            st.markdown(answer_markdown(m["content"], m["chunks"], i))
            render_sources(m["chunks"], set(m.get("cited", [])), i)
        else:
            st.markdown(m["content"])
        if m.get("meta"):
            st.caption(m["meta"])

# Suggested questions only before the first message
clicked = None
if not st.session_state.messages:
    cols = st.columns(len(DEMO_QUESTIONS))
    for col, q in zip(cols, DEMO_QUESTIONS, strict=True):
        if col.button(q, use_container_width=True):
            clicked = q

if quota_reached():
    st.info(QUOTA_MESSAGE.format(n=settings.max_questions_per_session))
prompt = st.chat_input("Ask a question about your documents…", disabled=quota_reached()) or clicked

cached = demo_cache.lookup(clicked, kb()) if clicked and prompt == clicked else None
if cached is not None:
    # Suggested question on the demo documents: pre-written answer, no LLM call, no quota used
    text, chunks = cached
    msg_idx = len(st.session_state.messages) + 1  # after the user message appended below
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        st.markdown(answer_markdown(text, chunks, msg_idx))
        cited = sorted(cited_numbers(text))
        render_sources(chunks, set(cited), msg_idx)
        meta = "⚡ cached demo answer · no LLM call"
        st.caption(meta)
    st.session_state.messages.append({"role": "assistant", "content": text, "meta": meta,
                                      "chunks": chunks, "cited": cited})
    prompt = None

if prompt:
    prompt = prompt[: settings.max_question_chars]
    if quota_reached():  # e.g. a suggested-question click after the quota is used up
        st.info(QUOTA_MESSAGE.format(n=settings.max_questions_per_session))
        st.stop()
    counted = not own_key()  # questions on the visitor's own key don't use the demo quota
    if counted:
        st.session_state.questions_asked += 1

    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            llm = get_llm(streaming=True, api_key=own_key() or None)
            t0 = time.perf_counter()
            with st.spinner("Searching documents…"):
                prepared = prepare(prompt, kb(), history, llm)
            t1 = time.perf_counter()
            msg_idx = len(st.session_state.messages)  # index this answer will get in the history
            answer_slot = st.empty()
            with answer_slot:
                text = st.write_stream(stream_answer(prepared, llm))
            t2 = time.perf_counter()

            refused = is_refusal(text)
            cited = sorted(cited_numbers(text)) if not refused else []
            if prepared.chunks and not refused:
                # Swap the streamed plain text for the version with clickable [n] links
                answer_slot.markdown(answer_markdown(text, prepared.chunks, msg_idx))
                render_sources(prepared.chunks, set(cited), msg_idx)
            parts = [f"retrieval {prepared.timings.get('retrieval_ms', 0):.0f} ms"]
            if "rerank_ms" in prepared.timings:
                parts.append(f"rerank {prepared.timings['rerank_ms']:.0f} ms")
            parts.append(f"total {(t2 - t0):.1f} s (answer {(t2 - t1):.1f} s)")
            if prepared.standalone_question != prompt:
                parts.append(f'searched for: "{prepared.standalone_question}"')
            meta = " · ".join(parts)
            st.caption(meta)
            st.session_state.messages.append({
                "role": "assistant", "content": text, "meta": meta,
                "chunks": [] if is_refusal(text) else prepared.chunks, "cited": cited,
            })
        except OSError as exc:
            st.error(str(exc))
        except Exception as exc:
            kind = llm_limit_kind(exc)
            if kind is not None:
                # Quota/limit problem, not a bug: friendly message, and the question is not counted
                if counted:
                    st.session_state.questions_asked -= 1
                logging.warning("Groq %s limit/auth error (%s key)", kind, "own" if own_key() else "demo")
                st.warning((OWN_KEY_MESSAGES if own_key() else LIMIT_MESSAGES)[kind])
            else:
                if own_key():  # no traceback: never risk the visitor's key in the logs
                    logging.error("Answering failed: %s: %s", type(exc).__name__, redact(str(exc)))
                else:
                    logging.exception("Answering failed")
                st.error("Something went wrong while answering. Please try again in a moment.")
                st.caption(redact(f"{type(exc).__name__}: {exc}"))

    # The input above was drawn before this question was counted: if it used the last demo
    # question, rerun so the visitor sees the quota message and a disabled input right away.
    # Outside the try block: st.rerun() works by raising, and the generic except must not eat it.
    if counted and quota_reached():
        st.rerun()
