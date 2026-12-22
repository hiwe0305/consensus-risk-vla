"""analysis/libero_risk.implied_slope: slope = -gain / dR with the CI mapped endpoint-wise; dR must be positive (a
medoid that does not lower risk has no defined slope, and dividing by a negative dR would flip the CI)."""

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import libero_risk  # noqa: E402


def test_slope_and_ci_order():
    assert libero_risk.implied_slope(3.0, -0.4, 6.2, 0.2) == (-15.0, -31.0, 2.0)


def test_rejects_non_positive_dr():
    with pytest.raises(ValueError):
        libero_risk.implied_slope(3.0, -0.4, 6.2, -0.1)
