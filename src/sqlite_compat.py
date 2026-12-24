"""
sqlite_compat.py — Give ChromaDB a new enough SQLite on old Linux hosts.

ChromaDB refuses to start with sqlite3 < 3.35. Streamlit Community Cloud runs Debian 11, whose
system SQLite is 3.34. If Python's built-in sqlite3 is too old and pysqlite3-binary (Linux-only
requirement) is installed, it replaces the sqlite3 module. Import this before chromadb.
"""

import sqlite3
import sys

MIN_SQLITE = (3, 35, 0)

if sqlite3.sqlite_version_info < MIN_SQLITE:
    try:
        import pysqlite3  # type: ignore[import-not-found]
    except ImportError:  # chromadb will raise its own, explicit error
        pass
    else:
        sys.modules["sqlite3"] = pysqlite3
