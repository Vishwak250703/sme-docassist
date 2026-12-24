"""
config.py — Single source of truth for every tunable setting.

Every value can be overridden with an environment variable (or .env file) or, on Streamlit
Community Cloud, in the app's Secrets settings (st.secrets). The environment wins, so the same
code runs locally, in Docker and on Community Cloud without edits.
"""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _secret(name: str) -> str | None:
    """A root-level value from st.secrets (Community Cloud Secrets / .streamlit/secrets.toml)."""
    try:
        import streamlit as st

        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:  # no secrets file, not running under Streamlit, ...: not configured
        pass
    return None


def _get(name: str, default: str) -> str:
    """Environment variable, else st.secrets, else the default. Empty values count as unset."""
    return os.environ.get(name) or _secret(name) or default


def _bool(name: str, default: bool) -> bool:
    return _get(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


# Opt-in for machines whose HTTPS traffic is re-signed by antivirus or a corporate proxy:
# verify TLS against the OS certificate store instead of certifi. Off by default, so
# Docker, CI and Community Cloud are unaffected. Runs at import time, before any HTTP client exists.
if _bool("USE_TRUSTSTORE", False):
    import truststore

    truststore.inject_into_ssl()


@dataclass(frozen=True)
class Settings:
    # ── LLM ────────────────────────────────────────────────────────────────────
    groq_api_key: str = _get("GROQ_API_KEY", "")
    llm_model: str = _get("LLM_MODEL", "openai/gpt-oss-120b")
    # Cheaper/faster model used automatically if the primary one fails (rate limit, outage)
    llm_fallback_model: str = _get("LLM_FALLBACK_MODEL", "openai/gpt-oss-20b")
    # gpt-oss models reason before answering: "low" keeps latency down for short factual
    # answers. The reasoning text itself is always hidden from the answer (see rag.get_llm).
    llm_reasoning_effort: str = _get("LLM_REASONING_EFFORT", "low")
    # Eval-only: a judge from a different model family than the generator, so the
    # faithfulness score is not a model grading its own answers.
    judge_model: str = _get("JUDGE_MODEL", "qwen/qwen3.8-27b")
    llm_timeout_s: float = float(_get("LLM_TIMEOUT_S", "30"))
    llm_max_retries: int = int(_get("LLM_MAX_RETRIES", "2"))

    # ── Embeddings & reranking ─────────────────────────────────────────────────
    # Multilingual: German and English questions land in the same vector space
    embedding_model: str = _get(
        "EMBEDDING_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )
    # Multilingual cross-encoder: rescores (question, chunk) pairs jointly — slower but more precise
    reranker_model: str = _get(
        "RERANKER_MODEL", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
    )
    reranker_enabled: bool = _bool("RERANKER_ENABLED", True)

    # ── Chunking ───────────────────────────────────────────────────────────────
    chunk_size: int = int(_get("CHUNK_SIZE", "900"))
    chunk_overlap: int = int(_get("CHUNK_OVERLAP", "150"))

    # ── Retrieval ──────────────────────────────────────────────────────────────
    candidates_per_retriever: int = int(_get("CANDIDATES_PER_RETRIEVER", "20"))
    rerank_pool: int = int(_get("RERANK_POOL", "12"))
    final_k: int = int(_get("FINAL_K", "5"))
    rrf_k: int = 60  # standard constant from the Reciprocal Rank Fusion paper

    # ── Guardrails for a public demo ───────────────────────────────────────────
    max_file_mb: int = int(_get("MAX_FILE_MB", "20"))
    max_files: int = int(_get("MAX_FILES", "5"))
    max_pages_per_file: int = int(_get("MAX_PAGES_PER_FILE", "300"))
    # LLM-answered questions per browser session on the shared key. Cached demo answers and
    # questions asked with the visitor's own Groq key don't count.
    max_questions_per_session: int = int(_get("MAX_QUESTIONS_PER_SESSION", "5"))
    max_question_chars: int = int(_get("MAX_QUESTION_CHARS", "1000"))
    history_turns: int = int(_get("HISTORY_TURNS", "3"))

    demo_dir: Path = PROJECT_ROOT / "data" / "demo"


settings = Settings()
