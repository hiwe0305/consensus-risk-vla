"""H1 (docs/PLAN_2026-12-06.md): path length and the motion-preserving medoid selector in flowbased_aac.ccs."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "flowbased_aac"))
from flowbased_aac import ccs  # noqa: E402


def test_path_length_absolute_sums_consecutive_steps():
    s = np.zeros((1, 10, 7))
    s[0, :, 0] = np.linspace(0, 0.09, 10)  # 1 cm per step along x
    assert np.allclose(ccs.path_length(s, 8), [0.07])  # 7 steps between the first 8 targets


def test_path_length_libero_delta_matches_integration():
    s = np.zeros((2, 10, 7))
    s[0, :, 0] = 0.1  # 0.1 x 0.05 m per step
    assert np.allclose(ccs.path_length(s, 10, "libero_delta"), [10 * 0.1 * 0.05, 0.0])


def _fan(spread_deg=90.0, short=(3, 9, 10, 16), n=20):
    """n straight trajectories fanning out over +-spread in xy; the `short` ones move a quarter as far."""
    th = np.deg2rad(np.linspace(-spread_deg, spread_deg, n))
    amp = np.ones(n)
    amp[list(short)] = 0.25
    t = np.linspace(0.1, 1.0, 10)
    s = np.zeros((n, 10, 7))
    s[:, :, 0] = (amp * np.cos(th))[:, None] * t * 0.1
    s[:, :, 1] = (amp * np.sin(th))[:, None] * t * 0.1
    return s, amp


def test_prefers_typical_amplitude():
    s, amp = _fan()
    assert amp[ccs.select_chunk(s, 8, cfg=ccs.VARIANTS["medoid"]).index] == 0.25  # the plain medoid shrinks
    assert amp[ccs.select_ampmedoid(s, 8)["index"]] == 1.0


def test_zero_motion_returns_medoid():
    rng = np.random.default_rng(1)
    s = np.zeros((20, 10, 7)) + rng.normal(0, 1e-9, (20, 10, 7))
    s[:, :, 3:6] = rng.normal(0, 0.3, (20, 1, 3))  # orientations differ, positions do not move
    assert ccs.select_ampmedoid(s, 8)["index"] == ccs.select_chunk(s, 8, cfg=ccs.VARIANTS["medoid"]).index


def test_small_n():
    s, _ = _fan(n=3, short=(1,))
    assert ccs.select_ampmedoid(s[:1], 8)["index"] == 0
    for n in (2, 3):
        r = ccs.select_ampmedoid(s[:n], 8)
        assert 0 <= r["index"] < n and r["n_kept"] >= 1


def test_is_a_real_sample_and_reports_rank():
    s, _ = _fan()
    r = ccs.select_ampmedoid(s, 8)
    assert r["index"] in range(20) and r["n_kept"] == 16 and 0.0 <= r["path_rank"] <= 1.0


def test_gripper_does_not_change_the_pick():
    s, _ = _fan()
    g = s.copy()
    g[::2, 5:, 6] = 1.0  # half the samples close the gripper mid-chunk
    assert ccs.select_ampmedoid(g, 8)["index"] == ccs.select_ampmedoid(s, 8)["index"]


def test_libero_delta_prefers_typical_amplitude():
    s, amp = _fan()
    d = np.diff(np.concatenate([np.zeros((20, 1, 7)), s], axis=1), axis=1) / 0.05  # deltas in robosuite units
    assert amp[ccs.select_ampmedoid(d, 10, action_space="libero_delta")["index"]] == 1.0
