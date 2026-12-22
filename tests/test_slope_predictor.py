import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import slope_predictor as sp  # noqa: E402


def test_within_task_slope_recovers_slope_despite_task_offsets():
    rng = np.random.default_rng(0)
    task = np.repeat(np.arange(5), 400)
    # tasks with higher risk are also easier: a pooled regression would get the sign wrong
    x = 0.2 * task + rng.normal(0, 0.1, task.size)
    y = 0.3 * task - 0.5 * x + rng.normal(0, 0.05, task.size)
    assert sp.within_task_slope(x, y, task) == pytest.approx(-0.5, abs=0.03)


def test_within_task_slope_accepts_string_task_labels():
    task = np.array(["a", "a", "b", "b"])
    assert sp.within_task_slope([0.0, 1.0, 5.0, 7.0], [1.0, 0.0, 1.0, 0.0], task) == pytest.approx(-0.6)


def test_within_task_slope_rejects_constant_x():
    with pytest.raises(ValueError):
        sp.within_task_slope(np.ones(6), np.arange(6.0), np.zeros(6))


def test_spearman_brown_doubles_half_length_reliability():
    assert sp.spearman_brown(0.5) == pytest.approx(2 / 3)
    assert sp.spearman_brown(1.0) == pytest.approx(1.0)


def test_rel_risks_sample0_central_vs_outlier():
    # 20 samples, 8 steps, 7 dims: sample 0 sits at the centre of the reference -> R_rel(sample0) < 1
    rng = np.random.default_rng(1)
    t = rng.normal(0, 0.01, (20, 8, 7))
    t[0] = 0.0
    out = sp.rel_risks(t, h=8, mode="rotvec")
    assert set(out) == {"full", "half_a", "half_b"}
    assert out["full"] < 1.0 and out["half_a"] < 1.0 and out["half_b"] < 1.0
    t[0] = 0.1  # far outlier
    assert sp.rel_risks(t, h=8, mode="rotvec")["full"] > 1.0
