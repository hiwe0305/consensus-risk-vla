"""Held-out risk helpers used by the paper: coupling_check.cold_risks drops the noise twin warm[j] from the reference
when the cold medoid's index j is in the reference half (10..19), and motion_bias.path_ratio compares the executed
sample's path with the mean path of all samples."""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import coupling_check as cc  # noqa: E402
import motion_bias as mb  # noqa: E402


def _chunks(rng, n):
    return rng.normal(0, 0.01, (n, 10, 7))


def test_cold_risks_drops_twin_only_in_reference_half():
    rng = np.random.default_rng(0)
    warm, stored = _chunks(rng, 20), _chunks(rng, 20)
    S = _chunks(rng, 20) * 3.0
    S[12] = warm[12]  # cold sample 12 is the exact twin of reference sample warm[12] ...
    S[[i for i in range(20) if i != 12]] *= 5.0  # ... and the most central cold sample, so it is the medoid
    r = cc.cold_risks(warm, stored, S)
    assert r["medoid_in_ref_half"] == 1.0
    assert r["medoid_decoupled"] > r["medoid"]  # removing the zero-distance twin raises the measured risk


def test_cold_risks_unchanged_when_medoid_in_pool_half():
    rng = np.random.default_rng(1)
    warm, stored = _chunks(rng, 20), _chunks(rng, 20)
    S = _chunks(rng, 20) * 5.0
    S[3] = 0.0  # central sample in the first half
    r = cc.cold_risks(warm, stored, S)
    assert r["medoid_in_ref_half"] == 0.0 and r["medoid_decoupled"] == r["medoid"]


def test_path_ratio_of_short_pick_is_below_one():
    s = np.zeros((1, 4, 10, 7))
    for k, a in enumerate((1.0, 1.0, 1.0, 0.25)):
        s[0, k, :, 0] = np.linspace(0, 0.1 * a, 10)
    assert np.isclose(mb.path_ratio(s, np.array([3]), 8), 0.25 / 0.8125)
    assert np.isclose(mb.path_ratio(s, np.array([0]), 8), 1.0 / 0.8125)
