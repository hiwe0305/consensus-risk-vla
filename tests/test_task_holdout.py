import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import task_holdout as th  # noqa: E402


def test_points_weight_episodes_or_tasks():
    # task a: two probe episodes and two rollouts; task b: one of each
    risk_rows = [("a", {"x": 1.0}), ("a", {"x": 3.0}), ("b", {"x": 5.0})]
    success = {"x": {("T1", "a", 0): 1.0, ("T1", "a", 1): 0.0, ("T1", "b", 0): 1.0}}
    ep = th.arm_points(risk_rows, success, ["x"], {"a", "b"}, weight="episode")
    tk = th.arm_points(risk_rows, success, ["x"], {"a", "b"}, weight="task")
    assert np.isclose(ep["x"][0], 3.0) and np.isclose(ep["x"][1], 100 * 2 / 3)
    assert np.isclose(tk["x"][0], (2.0 + 5.0) / 2) and np.isclose(tk["x"][1], 100 * (0.5 + 1.0) / 2)


def test_points_keep_only_the_requested_tasks():
    risk_rows = [("a", {"x": 1.0}), ("b", {"x": 5.0})]
    success = {"x": {("T1", "a", 0): 1.0, ("T1", "b", 0): 0.0}}
    pts = th.arm_points(risk_rows, success, ["x"], {"a"}, weight="episode")
    assert pts["x"] == (1.0, 100.0)


def test_score_fits_on_fitted_arms_and_scores_the_new_ones():
    fitted = {f"f{i}": (r, 70.0 - 40.0 * r) for i, r in enumerate([0.7, 0.8, 1.0])}
    new = {"n1": (0.75, 41.0), "n2": (0.9, 32.0)}
    out = th.score(fitted, new)
    assert np.isclose(out["slope"], -40.0) and np.isclose(out["intercept"], 70.0)
    assert np.isclose(out["errors"]["n1"], 41.0 - 40.0) and np.isclose(out["errors"]["n2"], 32.0 - 34.0)
    assert np.isclose(out["mae"], 1.5) and np.isclose(out["max_abs"], 2.0)


def test_leave_one_task_out_drops_each_task_once():
    rows = [(t, {"f0": 0.7, "f1": 1.0, "n": 0.8}) for t in "abc"]
    succ = {a: {("T1", t, 0): v for t in "abc"} for a, v in (("f0", 1.0), ("f1", 0.0), ("n", 1.0))}
    out = th.leave_one_task_out(rows, succ, ["f0", "f1"], ["n"], {"a", "b", "c"})
    assert sorted(out) == ["a", "b", "c"]
    assert all(np.isclose(v["slope"], -100 / 0.3) for v in out.values())


def test_track_aliases_are_merged_into_one_task():
    success = {"x": {("T1", "select_poker", 0): 1.0, ("T3", "select_nth_largest_poker", 0): 0.0}}
    out = th.canonical_success(success, {"select_nth_largest_poker": "select_poker"})
    assert out == {"x": {("T1", "select_poker", 0): 1.0, ("T3", "select_poker", 0): 0.0}}


def test_errors_from_a_given_line():
    out = th.errors_from_line(-40.0, 70.0, {"a": (0.75, 41.0), "b": (1.0, 26.0)})
    assert np.isclose(out["errors"]["a"], 1.0) and np.isclose(out["errors"]["b"], -4.0)
    assert np.isclose(out["mae"], 2.5) and np.isclose(out["max_abs"], 4.0)
