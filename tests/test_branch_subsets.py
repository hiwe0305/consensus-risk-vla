import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import branch_subsets as bs  # noqa: E402


def test_headroom_uses_only_the_masked_states():
    # state 0: candidate 1 always wins, medoid picks 0 -> headroom 1; state 1: all fail -> headroom 0
    y = np.zeros((2, 3, 2))
    y[0, 1, :] = 1.0
    pick = np.array([0, 0])
    high = np.array([True, False])
    both = bs.headroom_stats(y, pick, high, np.array([True, True]), reps=50)
    first = bs.headroom_stats(y, pick, high, np.array([True, False]), reps=50)
    assert np.isclose(both["H"]["est"], 0.5) and np.isclose(first["H"]["est"], 1.0)
    assert first["n"] == 1
    assert np.isclose(both["G"]["est"], (0 - 1 / 3 + 0) / 2)  # medoid 0 vs random 1/3 in state 0, 0 in state 1


def test_nine_task_mask_excludes_select_toy():
    tasks = np.array(["select_fruit", "select_toy", "add_condiment"])
    assert bs.nine_mask(tasks).tolist() == [True, False, True]
