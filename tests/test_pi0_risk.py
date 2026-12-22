"""analysis/pi0_risk.py (P1, docs/PLAN_2026-12-07.md section 2): held-out risk of the pi0 selectors and the registered
rule comparing the two transfer hypotheses (H-rel: same slope in R_rel; H-abs: slope scaled by the typical-risk ratio)."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import pi0_risk  # noqa: E402


def _cloud(n, rng, spread=0.01):
    x = np.zeros((n, 10, 7))
    x[..., :3] = rng.normal(0, spread, (n, 1, 3))
    x[..., 3:6] = 0.0
    return x


def test_central_sample_below_one_outlier_above():
    rng = np.random.default_rng(0)
    warm = _cloud(40, rng)
    warm[0, :, :3] = 0.0  # pool[0] = sample0 at the centre
    cold = _cloud(20, rng, 0.004)
    r = pi0_risk.decision_risks(warm, cold, cold)
    assert r["sample0"] < 1.0
    warm[0, :, :3] = 0.08  # sample0 far out
    assert pi0_risk.decision_risks(warm, cold, cold)["sample0"] > 1.5
    assert r["cold50medoid"] < 1.0 and r["base_m"] > 0


def test_rule_picks_smaller_error_and_requires_fit():
    rel = {"sample0": 1.0, "medoid_20": 0.90, "cold50": 0.95, "cold50medoid": 0.88}
    obs = {"medoid_20": 2.6, "cold50": 1.2, "cold50medoid": 2.4}
    out = pi0_risk.transfer_rule(rel, slope=-42.38, k_abs=0.6, observed=obs)
    # H-rel predicts 4.2 / 2.1 / 5.1, H-abs 2.5 / 1.3 / 3.1: H-abs is closer and every error <= 2.5
    assert out["winner"] == "H-abs" and out["fits"] is True
    out = pi0_risk.transfer_rule(rel, slope=-42.38, k_abs=0.6, observed={k: v + 6 for k, v in obs.items()})
    assert out["fits"] is False
