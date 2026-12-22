import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import matched_risk as mrk  # noqa: E402


def test_secants_point_and_draws():
    R = {"a": 0.7, "b": 1.0, "c": 1.5}
    S = {"a": 40.0, "b": 28.0, "c": 18.0}
    Rb = {k: np.full(3, v) for k, v in R.items()}
    Sb = {k: np.full(3, v) for k, v in S.items()}
    out = mrk.secants(R, S, Rb, Sb, chain=("a", "b", "c"))
    assert out["a->b"]["slope"] == -40.0 and out["b->c"]["slope"] == -20.0
    assert np.allclose(out["b->c"]["draws"], -20.0)


def test_monotone_error_bound():
    assert mrk.monotone_error_bound(-0.005, -3.0) == 1.5
    assert mrk.monotone_error_bound(0.01, -3.0) == 0.0  # higher risk, lower success: consistent with monotone
    assert mrk.monotone_error_bound(-0.01, 2.0) == 0.0
