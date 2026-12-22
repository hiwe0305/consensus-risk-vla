"""analysis/build_readme.apply_filter: the trial_lt filter keeps a finished, registered comparison on its own trials when an
arm is later extended (B1 on trials 0-49 after the H1 wave adds trials 50-99)."""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import build_readme  # noqa: E402


def test_trial_lt_keeps_only_lower_trials():
    keys = [("all", "KettleBoiling", t) for t in (0, 49, 50, 99)]
    assert build_readme.apply_filter(keys, {"trial_lt": 50}) == keys[:2]


def test_trial_lt_combines_with_tasks():
    keys = [("all", "KettleBoiling", 3), ("all", "PreSoakPan", 3), ("all", "PreSoakPan", 70)]
    assert build_readme.apply_filter(keys, {"trial_lt": 50, "tasks": ["PreSoakPan"]}) == [("all", "PreSoakPan", 3)]


def test_scope_text_handles_scalar_filters():
    assert build_readme.scope_text({"trial_lt": 50, "tasks": ["select_toy"]}) == "trial_lt: 50, tasks: select_toy"
    assert build_readme.scope_text({}) == "tất cả"
