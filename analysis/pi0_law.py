#!/usr/bin/env python3
"""P3 (docs/PLAN_2026-12-07.md section 5): calibrate-then-predict on pi0.

P1 showed that the pi0.5 slope of the risk law does not transfer to pi0 (MEDOID_THEORY 3.3). The claim the paper can make
instead is "the law's shape transfers; its slope must be calibrated per policy-environment pair from a few arms". This
script fits the law on the 4 pi0 arms of X1 (R_rel from the P1 probe, 9 non-toy tasks) and predicts the two new pi0 arms
(cold75_h8, cold75medoid_h8) before they run, next to the contrast prediction with the pi0.5 slope anchored at pi0
sample0. Bands: prediction +- 3 points, judged as a paired difference against vpi0:medoid_h8 (as in M1).

  python analysis/pi0_law.py  ->  prints the fit, the predictions and the comparison ranges (copied into experiments.json)
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))

FIT_ARMS = {"sample0": "vpi0:sample0_h8", "medoid_20": "vpi0:medoid_h8", "cold50": "vpi0:cold50_h8",
            "cold50medoid": "vpi0:cold50medoid_h8"}
NEW_ARMS = {"cold75": "vpi0:cold75_h8", "cold75medoid": "vpi0:cold75medoid_h8"}
REF_ARM = "vpi0:medoid_h8"
PI05_SLOPE = -42.38


def fit(points: dict) -> dict:
    """Least-squares line through {name: (R_rel, success %)}."""
    x = np.array([p[0] for p in points.values()]); y = np.array([p[1] for p in points.values()])
    sl, ic = np.polyfit(x, y, 1)
    return {"slope": float(sl), "intercept": float(ic), "r": float(np.corrcoef(x, y)[0, 1]),
            "max_abs_err": float(np.abs(y - (ic + sl * x)).max())}


def band(pred: float, ref_success: float, tol: float = 3.0) -> tuple[float, float]:
    """Range of the paired difference (new arm - reference arm) that keeps |observed - pred| <= tol."""
    return pred - ref_success - tol, pred - ref_success + tol


def success9(data, arm: str) -> float:
    v = [s for k, s in data.get(arm).items() if k[1] != "select_toy"]
    return 100.0 * float(np.mean(v))


def main() -> int:
    import build_readme as br
    data = br.Data(json.loads((ROOT / "results" / "experiments.json").read_text()))
    risk = json.loads((ROOT / "results" / "vlabench" / "cluster" / "P1_pi0_risk.json").read_text())["groups"]["other9"]
    pts = {a: (risk[a][0], success9(data, arm)) for a, arm in FIT_ARMS.items()}
    f = fit(pts)
    ref = success9(data, REF_ARM)
    out = {"fit": {k: round(v, 3) for k, v in f.items()}, "points": {a: [round(p[0], 4), round(p[1], 2)] for a, p in pts.items()},
           "reference": {"arm": REF_ARM, "success_other9": round(ref, 2)}, "predictions": {}}
    for a, arm in NEW_ARMS.items():
        r = risk[a][0]
        pred = f["intercept"] + f["slope"] * r
        contrast = pts["sample0"][1] + PI05_SLOPE * (r - pts["sample0"][0])
        lo, hi = band(pred, ref)
        out["predictions"][arm] = {"R_rel": round(r, 4), "pred_pi0_law": round(pred, 2),
                                   "contrast_pi05_slope": round(contrast, 2), "range_vs_ref": [round(lo, 2), round(hi, 2)]}
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
