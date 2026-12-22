"""Twin-free check of the held-out risk of cold medoids (analysis/risk_estimator_check.py)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import risk_estimator_check as rc  # noqa: E402


def test_estimators_agree_without_coupling_or_selection():
    D, SS, TW = np.ones((20, 20)), np.ones((20, 20)), np.ones((20, 20))
    e = rc.split_estimates(D, SS, TW, np.arange(10), np.arange(10, 20))
    assert all(np.isclose(v, 1.0) for v in e.values())


def test_twin_lowers_only_the_original_estimator():
    D = np.ones((20, 20)) - 0.5 * np.eye(20)  # sample k is close to its own twin k
    SS, TW = np.ones((20, 20)), np.ones((20, 20))
    e = rc.split_estimates(D, SS, TW, np.arange(10), np.arange(10, 20))
    assert np.isclose(e["original"], 0.95)
    assert all(np.isclose(e[k], 1.0) for k in ("clean", "twin_dropped", "twin_dropped_both"))


def test_central_twin_biases_the_drop_both_base_upwards():
    D, SS, TW = np.ones((20, 20)), np.ones((20, 20)), np.ones((20, 20))
    SS[3] = 0.5
    TW[:, 3] = 0.5  # sample 3 is the medoid and its twin is central
    e = rc.split_estimates(D, SS, TW, np.arange(10), np.arange(10, 20))
    assert (
        np.isclose(e["clean"], 1.0)
        and np.isclose(e["twin_dropped"], 1 / 0.95)
        and np.isclose(e["twin_dropped_both"], 1.0)
    )
