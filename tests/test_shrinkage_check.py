import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import shrinkage_check as sc  # noqa: E402


def _paths(rng, n=20, h=8, spread=1.0):
    steps = rng.normal(0, 1, (n, h, 3)) * spread + np.array([1.0, 0, 0])
    return np.cumsum(steps, axis=1)  # positions from a common start at 0


def test_mean_path_never_longer_than_mean_of_paths():
    rng = np.random.default_rng(0)
    for spread in (0.0, 0.3, 2.0):
        P = _paths(rng, spread=spread)
        L = sc.path(P)
        assert sc.path(P.mean(axis=0)[None])[0] <= L.mean() + 1e-12
    P = _paths(rng, spread=0.0)  # identical step directions: equality
    assert sc.path(P.mean(axis=0)[None])[0] == pytest.approx(sc.path(P).mean())


def test_squared_medoid_is_nearest_to_mean_and_obeys_bound():
    rng = np.random.default_rng(1)
    for _ in range(50):
        P = _paths(rng, spread=rng.uniform(0.1, 3.0))
        m = sc.medoid_sq(P)
        dev = np.linalg.norm((P - P.mean(axis=0)).reshape(len(P), -1), axis=1)
        assert m == int(np.argmin(dev))
        h = P.shape[1]
        assert sc.path(P[m][None])[0] <= sc.path(P.mean(axis=0)[None])[0] + 2 * np.sqrt(h) * dev[m] + 1e-9
