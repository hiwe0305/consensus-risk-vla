import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import equal_risk_tasks as er  # noqa: E402


def test_task_means_average_decisions_within_episode_first():
    rows = [
        {"task": "a", "ep": "e1", "x": 1.0},
        {"task": "a", "ep": "e1", "x": 3.0},  # episode e1 mean 2
        {"task": "a", "ep": "e2", "x": 8.0},  # episode e2 mean 8
        {"task": "b", "ep": "e3", "x": 5.0},
    ]
    out = er.episode_means(rows, ["x"])
    assert out == {"a": {"e1": {"x": 2.0}, "e2": {"x": 8.0}}, "b": {"e3": {"x": 5.0}}}


def test_paired_difference_uses_common_keys_in_points():
    a = {("T1", "t", 0): 1.0, ("T1", "t", 1): 1.0, ("T1", "t", 2): 0.0}
    b = {("T1", "t", 0): 0.0, ("T1", "t", 1): 1.0, ("T1", "t", 3): 1.0}
    est, lo, hi = er.paired_diff(a, b, np.random.default_rng(0), reps=200)
    assert np.isclose(est, 100 * (1 + 0) / 2)  # keys 0 and 1 only
    assert lo <= est <= hi


def test_pooled_episodes_do_not_depend_on_task_iteration_order():
    em = {"b": {"e2": {"x": 2.0}}, "a": {"e1": {"x": 1.0}}, "c": {"e3": {"x": 3.0}}}
    first = er.pooled_episodes(em, {"c", "a", "b"})
    assert first == er.pooled_episodes(em, ["b", "c", "a"]) == [{"x": 1.0}, {"x": 2.0}, {"x": 3.0}]
