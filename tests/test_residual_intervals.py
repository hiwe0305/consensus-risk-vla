import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))

from residual_intervals import residual_intervals  # noqa: E402


def test_k1_reproduces_registered_parametric_interval():
    r = residual_intervals(-5.93, -7.92, -3.85, 0.065, 0.059, 0.071)
    assert r["residual"] == -3.11
    assert r["parametric"] == [-5.21, -1.01]  # F3, reported before K3 was registered
    assert abs(r["P_residual_ge_0"] - 0.002) < 0.001


def test_intervals_widen_with_structural_scatter():
    r = residual_intervals(-5.34, -7.42, -3.35, 0.066, 0.0584, 0.0743)
    w = [b - a for a, b in (r["parametric"], r["structural_0.6"], r["conservative_1.18"])]
    assert w[0] < w[1] < w[2]
    assert r["pred"] == -2.86
