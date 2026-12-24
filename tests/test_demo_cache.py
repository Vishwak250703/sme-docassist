"""The cached demo answers must stay true to the demo PDFs and match the app's buttons."""

import ast
import re
from pathlib import Path

import pytest

import demo_cache
from rag import cited_numbers

APP = Path(__file__).resolve().parent.parent / "src" / "app.py"


def app_demo_questions() -> list[str]:
    tree = ast.parse(APP.read_text(encoding="utf-8"))
    node = next(n for n in ast.walk(tree) if isinstance(n, ast.Assign)
                and any(getattr(t, "id", None) == "DEMO_QUESTIONS" for t in n.targets))
    return ast.literal_eval(node.value)


def test_every_button_has_a_cached_answer():
    assert set(app_demo_questions()) == set(demo_cache.cached_answers())


@pytest.mark.parametrize("question", list(demo_cache.cached_answers()))
def test_cached_figures_appear_on_the_cited_page(question, demo_kb):
    answer, chunks = demo_cache.lookup(question, demo_kb)
    assert cited_numbers(answer) <= {c.n for c in chunks}
    page_text = " ".join(c.doc.page_content for c in chunks)
    # Every number / code in the answer must be printed on the cited page
    for figure in re.findall(r"\d[\d.,-]*\d|\d", re.sub(r"\[\d+\]", "", answer)):
        assert figure in page_text, f"{figure!r} from the cached answer is not on the cited page"


def test_lookup_needs_the_demo_documents(make_kb, handbook):
    kb = make_kb()
    kb.add(handbook)  # report not loaded → its cached answer can't be shown
    assert demo_cache.lookup("Wie hoch war der Umsatz 2025?", kb) is None
    assert demo_cache.lookup("Wie viele Tage Homeoffice sind erlaubt?", kb) is not None
    assert demo_cache.lookup("Not a suggested question", kb) is None
