import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "flowbased_aac"))
import keystone_risk as kr  # noqa: E402
from flowbased_aac.ccs import select_keystone  # noqa: E402


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def _samples_across_pi(seed=0, n=20, h=10):
    """Continuous samples whose roll straddles +-pi, plus their wrapped (stored) version."""
    rng = np.random.default_rng(seed)
    cont = np.zeros((n, h, 7))
    cont[..., :3] = rng.normal(0, 0.01, size=(n, h, 3))
    cont[..., 3] = np.pi - 0.02 + rng.normal(0, 0.05, size=(n, h))
    cont[..., 4:6] = rng.normal(0, 0.05, size=(n, h, 2))
    cont[..., 6] = 1.0
    stored = cont.copy()
    stored[..., 3:6] = _wrap(stored[..., 3:6])
    return cont, stored


def test_unwrap_recovers_differences_of_continuous_angles():
    cont, stored = _samples_across_pi()
    assert np.ptp(stored[..., 3]) > np.pi  # the stored angles do wrap
    W = np.array([65.0, 70.0, 61.0, 0.16, 14.0, 0.56, 2.0])
    X = kr.keystone_space(stored, W, "unwrap")
    Y = cont * W
    # equal up to one common offset per (step, dimension)
    np.testing.assert_allclose(X - X[0:1], Y - Y[0:1], atol=1e-9)


def test_unwrap_gives_the_pick_of_the_continuous_space():
    W = np.array([65.0, 70.0, 61.0, 0.16, 14.0, 0.56, 2.0])
    for seed in range(5):
        cont, stored = _samples_across_pi(seed)
        assert select_keystone(kr.keystone_space(stored, W, "unwrap"))["index"] == select_keystone(cont * W)["index"]


def test_unknown_mode_raises():
    with pytest.raises(ValueError):
        kr.keystone_space(np.zeros((2, 3, 7)), np.ones(7), "other")
