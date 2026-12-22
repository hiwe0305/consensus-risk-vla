import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import failure_decomposition as fd  # noqa: E402


def test_vlabench_type_broad_and_narrow():
    assert fd.vlabench_type(1, 1.0, 1.0) == "S"
    assert fd.vlabench_type(0, 1.0, 0.0) == "A"  # reached the target, no sub-goal
    assert fd.vlabench_type(0, 0.0, 0.5) == "A"  # partial progress (broad)
    assert fd.vlabench_type(0, 0.0, 0.5, narrow=True) == "B"
    assert fd.vlabench_type(0, 0.0, 0.0) == "B"


def test_libero_type_uses_partial_goal_predicates():
    assert fd.libero_type(1, 2) == "S"
    assert fd.libero_type(0, 1) == "A"
    assert fd.libero_type(0, 0) == "B"


def test_calibrated_prediction_scales_with_predictor():
    # c fitted on the reference pair reproduces it, and halving the predictor halves the prediction
    c = fd.calibrate(gain=10.0, x=0.5, dR=0.2)
    assert fd.predict(c, 0.5, 0.2) == pytest.approx(10.0)
    assert fd.predict(c, 0.25, 0.2) == pytest.approx(5.0)


def test_standardised_sse():
    obs = [{"diff": 1.0, "lo": -0.96, "hi": 2.96}]  # se = 1
    assert fd.sse(obs, [3.0]) == pytest.approx(4.0)


def test_predicate_true_from_the_start_is_not_progress():
    assert fd.achieved("133")
    for v in ("", "-1", "None", "nan", "0", " 0 "):  # never true, or already true before the robot moves
        assert not fd.achieved(v), v
