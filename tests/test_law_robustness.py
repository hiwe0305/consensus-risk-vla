import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import law_robustness as lr  # noqa: E402


def test_loao_on_exact_line_has_zero_error():
    pts = {f"a{i}": (x, 70.0 - 40.0 * x) for i, x in enumerate([0.7, 0.75, 0.8, 0.9, 1.0])}
    out = lr.loao(pts)
    assert set(out) == set(pts)
    assert all(abs(v["error"]) < 1e-9 for v in out.values())
    assert all(abs(v["slope"] + 40.0) < 1e-9 for v in out.values())


def test_loao_error_is_observed_minus_prediction_from_the_others():
    pts = {"a": (0.0, 0.0), "b": (1.0, 1.0), "c": (2.0, 2.0), "d": (3.0, 5.0)}
    out = lr.loao(pts)
    assert np.isclose(out["d"]["error"], 5.0 - 3.0)


def test_within_task_slope_removes_task_intercepts():
    # two tasks with the same slope -10 and very different intercepts
    per_task = {"t1": {"a": (0.8, 52.0), "b": (1.0, 50.0)}, "t2": {"a": (0.8, 12.0), "b": (1.0, 10.0)}}
    assert np.isclose(lr.within_task_slope(per_task), -10.0)
