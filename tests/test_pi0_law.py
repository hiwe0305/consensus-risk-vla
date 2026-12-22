import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import pi0_law  # noqa: E402


def test_fit_recovers_exact_line():
    pts = {"a": (1.0, 30.0), "b": (0.8, 32.0), "c": (0.75, 32.5)}
    f = pi0_law.fit(pts)
    assert abs(f["slope"] + 10.0) < 1e-9 and abs(f["intercept"] - 40.0) < 1e-9
    assert abs(f["r"] + 1.0) < 1e-9


def test_band_is_paired_difference_against_reference():
    lo, hi = pi0_law.band(pred=32.6, ref_success=34.2, tol=3.0)
    assert abs(lo - (-4.6)) < 1e-9 and abs(hi - 1.4) < 1e-9
