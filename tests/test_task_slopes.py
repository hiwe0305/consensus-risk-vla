"""O2 per-task slopes: the success side must use the same task names as the risk side (analysis/task_slopes.py)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import task_slopes as ts  # noqa: E402


def test_task_success_includes_track3_aliases():
    rows = {
        ("T1", "select_poker", "0"): 1,
        ("T1", "select_poker", "1"): 1,
        ("T3", "select_nth_largest_poker", "0"): 0,
        ("T3", "select_nth_largest_poker", "1"): 0,
        ("T1", "select_toy", "0"): 1,
    }
    assert sorted(ts.task_success(rows, "select_poker")) == [0, 0, 1, 1]
