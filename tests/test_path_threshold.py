import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import path_threshold as pt  # noqa: E402


def _line_pool():
    # 6 straight 1-D trajectories (h=4, 7 dims, only x moves): step sizes 0.1 .. 0.6
    steps = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    pre = np.zeros((6, 4, 7))
    pre[:, :, 0] = steps[:, None] * np.arange(1, 5)[None]
    return pre, steps * 4


def test_threshold_keeps_only_long_samples():
    pre, pl = _line_pool()
    picks = pt.picks(pre, pl, "euler")
    # q=0.5 keeps the three longest (0.4, 0.5, 0.6); their medoid is the middle one
    assert picks["q50"] == 4
    # unrestricted medoid of 6 evenly spaced lines is one of the two central ones
    assert picks["medoid"] in (2, 3)


def test_path_matched_picks_inside_band_around_median():
    pre, pl = _line_pool()
    i = pt.picks(pre, pl, "euler")["matched"]
    assert 0.9 * np.median(pl) <= pl[i] <= 1.1 * np.median(pl) or i == pt.picks(pre, pl, "euler")["medoid"]


def test_zero_motion_falls_back_to_medoid():
    pre = np.zeros((5, 4, 7))
    pl = np.zeros(5)
    p = pt.picks(pre, pl, "euler")
    assert len(set(p.values()) - {p["sample0"]}) <= 1 and p["q10"] == p["medoid"]
