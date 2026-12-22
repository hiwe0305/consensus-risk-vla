import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import prediction_baselines as pb  # noqa: E402

FIT_ARMS = ["sample0", "rejrand", "medoid_5", "cold50", "medoid_10", "medoid_20", "cold50medoid"]
R_FIT = dict(zip(FIT_ARMS, [1.02, 0.89, 0.80, 0.78, 0.75, 0.73, 0.715]))
R_NEW = {
    "cold25medoid": 0.718,
    "cold75medoid": 0.716,
    "cold75": 0.854,
    "w1_lambda0": 0.825,
    "w1_lambda0.01": 0.738,
    "w1_lambda0.20": 0.738,
}


def on_line(r):
    return 70.0 - 40.0 * r


def test_risk_lines_recover_an_exact_line():
    fitted = {a: (r, on_line(r)) for a, r in R_FIT.items()}
    preds = pb.predict_all(fitted, R_NEW)
    for name in ("eq4_7arm", "two_point", "three_point"):
        for arm, r in R_NEW.items():
            assert np.isclose(preds[name][arm], on_line(r)), (name, arm)


def test_two_point_line_uses_only_single_and_medoid20():
    fitted = {a: (r, on_line(r)) for a, r in R_FIT.items()}
    moved = dict(fitted, medoid_5=(0.80, 10.0), rejrand=(0.89, 90.0))
    assert pb.predict_all(moved, R_NEW)["two_point"] == pb.predict_all(fitted, R_NEW)["two_point"]
    assert pb.predict_all(moved, R_NEW)["three_point"] != pb.predict_all(fitted, R_NEW)["three_point"]


def test_flat_predicts_the_default_medoid_everywhere():
    fitted = {a: (r, on_line(r)) for a, r in R_FIT.items()}
    flat = pb.predict_all(fitted, R_NEW)["flat_medoid"]
    assert all(np.isclose(v, fitted["medoid_20"][1]) for v in flat.values())


def test_lookup_interpolates_in_noise_scale_without_risk():
    fitted = {a: (r, s) for (a, r), s in zip(R_FIT.items(), [25.0, 31.0, 33.0, 35.0, 35.5, 36.0, 40.0])}
    lk = pb.predict_all(fitted, R_NEW)["lookup_no_risk"]
    assert np.isclose(lk["cold75medoid"], (36.0 + 40.0) / 2)  # medoid at s = 1 and s = 0.5
    assert np.isclose(lk["cold25medoid"], 40.0)  # clamped at the coldest fitted medoid
    assert np.isclose(lk["cold75"], (25.0 + 35.0) / 2)  # single sample at s = 1 and s = 0.5
    for arm in ("w1_lambda0", "w1_lambda0.01", "w1_lambda0.20"):
        assert np.isclose(lk[arm], 36.0)  # a metric change carries no information without risk


def test_error_summary_is_observed_minus_predicted():
    out = pb.error_summary({"a": 10.0, "b": 20.0}, {"a": 11.0, "b": 16.0})
    assert out["errors"] == {"a": 1.0, "b": -4.0}
    assert np.isclose(out["mae"], 2.5)
    assert np.isclose(out["rmse"], np.sqrt((1 + 16) / 2))
    assert np.isclose(out["max_abs"], 4.0)
    assert out["within_3"] == 1
