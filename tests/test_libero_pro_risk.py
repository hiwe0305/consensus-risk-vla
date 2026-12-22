"""analysis/libero_pro_risk.py grade(): the registered L4/X2 criteria (experiments.json) applied to a paired comparison
and dR. V: sample0 success in range; S1: CI upper end < 47.3 * dR; S2: 11.9 * dR or 16.5 * dR inside the CI."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import libero_pro_risk as lp  # noqa: E402


def test_shallow_gain_rejects_vlabench_slope_and_matches_libero():
    c = {"diff": 2.0, "lo": -1.0, "hi": 5.0, "rb": 60.0}
    g = lp.grade(c, dR=0.2, v_range=(20, 97))
    assert g["V"] is True
    assert g["S1"]["threshold"] == 9.46 and g["S1"]["pass"] is True  # 5.0 < 47.3 * 0.2
    assert g["S2"]["pass"] is True and g["S2"]["predicted"] == {"L3a_11.9": 2.38, "L3b_16.5": 3.3}
    assert g["implied_slope"] == -10.0 and g["implied_slope_ci"] == [-25.0, 5.0]


def test_steep_gain_keeps_vlabench_slope_and_misses_libero():
    c = {"diff": 9.0, "lo": 7.0, "hi": 11.0, "rb": 50.0}
    g = lp.grade(c, dR=0.2, v_range=(20, 97))
    assert g["S1"]["pass"] is False and g["S2"]["pass"] is False


def test_validity_out_of_range():
    assert lp.grade({"diff": 0.0, "lo": -1.0, "hi": 1.0, "rb": 98.0}, dR=0.2, v_range=(20, 97))["V"] is False
