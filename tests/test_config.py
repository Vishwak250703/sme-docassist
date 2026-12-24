"""Settings come from the environment first, then st.secrets (Streamlit Community Cloud)."""

import importlib
import sys
import types

import pytest
import streamlit

import config


@pytest.fixture
def reload_config(monkeypatch):
    """Re-import config under patched env/secrets (defaults are read at import), then restore it."""
    def _reload(env: dict, secrets: dict | None):
        for name in ("GROQ_API_KEY", "MAX_QUESTIONS_PER_SESSION"):
            monkeypatch.delenv(name, raising=False)
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        if secrets is not None:
            monkeypatch.setattr(streamlit, "secrets", secrets)
        monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: None)  # ignore a local .env
        return importlib.reload(config)

    yield _reload
    monkeypatch.undo()
    importlib.reload(config)


def test_groq_key_from_st_secrets(reload_config):
    cfg = reload_config(env={}, secrets={"GROQ_API_KEY": "gsk_from_secrets", "MAX_QUESTIONS_PER_SESSION": 3})
    assert cfg.settings.groq_api_key == "gsk_from_secrets"
    assert cfg.settings.max_questions_per_session == 3


def test_environment_wins_over_st_secrets(reload_config):
    cfg = reload_config(env={"GROQ_API_KEY": "gsk_from_env"}, secrets={"GROQ_API_KEY": "gsk_from_secrets"})
    assert cfg.settings.groq_api_key == "gsk_from_env"


def test_missing_secrets_file_is_not_an_error(reload_config):
    class NoSecretsFile:
        def __contains__(self, name):
            raise FileNotFoundError("No secrets found")

    cfg = reload_config(env={}, secrets=NoSecretsFile())
    assert cfg.settings.groq_api_key == ""
    assert cfg.settings.max_questions_per_session == 5


def test_sqlite_compat_swaps_in_pysqlite3_when_too_old(monkeypatch):
    import sqlite3

    fake = types.ModuleType("pysqlite3")
    monkeypatch.setitem(sys.modules, "pysqlite3", fake)
    monkeypatch.setitem(sys.modules, "sqlite3", sqlite3)
    monkeypatch.setattr(sqlite3, "sqlite_version_info", (3, 34, 1))  # Debian 11
    sys.modules.pop("sqlite_compat", None)
    importlib.import_module("sqlite_compat")
    assert sys.modules["sqlite3"] is fake
