"""S14 directionality index: rho = sum_t |mu_t - o| / mean_i sum_t |p_t(a_i) - o| and the medoid path ratio."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import directionality_index as di  # noqa: E402

STEPS = np.arange(1, 11)[:, None] / 10


def _fan(n: int) -> np.ndarray:
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return STEPS[None] * np.stack([np.cos(ang), np.sin(ang), np.zeros(n)], 1)[:, None]


def test_identical_straight_rays_have_directionality_one():
    P = np.repeat((STEPS * np.array([0.3, -0.1, 0.2]))[None], 20, 0)
    assert abs(di.directionality(P, np.zeros(3)) - 1.0) < 1e-12


def test_opposite_pairs_have_directionality_near_zero():
    assert di.directionality(_fan(20), np.zeros(3)) < 1e-9


def test_stub_medoid_has_path_ratio_below_one():
    P = np.concatenate([_fan(20), (0.25 * STEPS * np.array([1.0, 0.0, 0.0]))[None]])
    assert di.path_ratio(P, m=20, include_start=True) < 1
    assert abs(di.path_ratio(P[:20], m=0, include_start=True) - 1.0) < 1e-12


def test_fingerprint_changes_with_the_bank_list(tmp_path):
    a, b = tmp_path / "a.npz", tmp_path / "b.npz"
    a.write_bytes(b"x")
    b.write_bytes(b"yy")
    assert di._fingerprint([str(a)]) == di._fingerprint([str(a)])
    assert di._fingerprint([str(a)]) != di._fingerprint([str(a), str(b)])
