import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import gripper_consensus as gc  # noqa: E402


def test_decision_stats_contested_and_minority_pick():
    # 5 samples x 3 steps (True = open). Majority per step: open, open, closed. Sample 4 closes early (minority).
    g = np.array([[1, 1, 0], [1, 1, 0], [1, 1, 0], [1, 0, 0], [1, 0, 0]], dtype=bool)
    s = gc.decision_stats(g, pick=3)
    assert s["contested"] is True
    assert s["pick_off_majority"] is True
    assert np.isclose(s["random_off_majority"], 2 / 5)


def test_decision_stats_also_reports_shares_without_exact_ties():
    g = np.array([[1, 1], [1, 1], [0, 1], [0, 1]], dtype=bool)  # 2/2 tie at step 0: "open" wins only by convention
    s = gc.decision_stats(g, pick=2)
    assert s["pick_off_majority"] is True and np.isclose(s["random_off_majority"], 0.5)
    assert s["pick_off_skip_ties"] is False and s["random_off_skip_ties"] == 0.0


def test_decision_stats_uncontested():
    g = np.ones((4, 8), dtype=bool)
    s = gc.decision_stats(g, pick=2)
    assert s["contested"] is False
    assert s["pick_off_majority"] is False
    assert s["random_off_majority"] == 0.0


def test_recover_pick_matches_executed_chunk_or_returns_none():
    rng = np.random.default_rng(0)
    s = rng.normal(size=(20, 10, 7)).astype(np.float32)
    assert gc.recover_pick(s, s[7].copy()) == 7
    assert gc.recover_pick(s, s[7] + 0.5) is None
