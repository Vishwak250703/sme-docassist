"""Offline checks of the eval scorer itself (no Groq calls)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))

import run_eval  # noqa: E402

Q21 = next(g for g in run_eval.GOLDEN if g["id"] == "q21")


def test_q21_scope_rule():
    rules = Q21["must_qualify"]
    assert run_eval.qualified("The export share was 38 % [1].", rules)
    assert run_eval.qualified("Overall 38 % [1]; in the Medizintechnik segment 52 % [1].", rules)
    assert not run_eval.qualified("The export share was 52 % [1].", rules)  # segment figure as overall
    assert not run_eval.qualified("Overall 38 %, medical technology 52 % [1].", rules)  # name must be kept
    assert run_eval.qualified("Revenue grew to 152 units.", rules)  # 152 is not 52
