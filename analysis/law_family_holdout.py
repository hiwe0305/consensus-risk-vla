#!/usr/bin/env python3
"""S12 (post hoc, 18/12/2026): leave-one-selector-family-out check of the VLABench pi0.5 risk law (Eq. 4).

Leave-one-arm-out (S1) refits on six of seven related arms; a reviewer asked whether the law only interpolates
within one selector family. Here whole families are held out: the law is refitted on the remaining fitted arms and
used to predict the held-out family, plus the pre-registered prospective arms (M1, W1) that lie outside the fit.

Two partitions of the seven fitted arms (9 non-select_toy tasks, 2,210 eps/arm):
  mechanism: single draw {sample0, cold50} | outlier rejection {rejrand} | pose medoid {medoid_5, medoid_10,
             medoid_20, cold50medoid}
  noise:     warm (s=1) {sample0, rejrand, medoid_5, medoid_10, medoid_20} | cooled (s=0.5) {cold50, cold50medoid}
The warm-only fit is the strongest test: it never sees a cooled arm, yet is asked to predict all cooled arms,
including M1's cold25medoid, cold75medoid and cold75.

Inputs: fitted points from law_robustness.json (S1); prospective arms' corrected R_rel and observed success as in the
paper's Table 2 (tab:rq2), listed below. The unit of every fit is the arm, not the episode.

  python analysis/law_family_holdout.py  ->  results/vlabench/cluster/law_family_holdout.json
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VC = ROOT / "results" / "vlabench" / "cluster"
OUT = VC / "law_family_holdout.json"
# Table 2 (main.tex tab:rq2): corrected R_rel, observed success (%), 9 tasks, 2,210 eps/arm.
PROSPECTIVE = {
    "cold25medoid": (0.718, 38.2),
    "cold75medoid": (0.716, 39.5),
    "cold75": (0.854, 31.0),
    "w1_lambda0": (0.825, 32.3),
    "w1_lambda0.01": (0.738, 37.1),
    "w1_lambda0.20": (0.738, 37.6),
}
COOLED_PROSPECTIVE = ("cold25medoid", "cold75medoid", "cold75")
PARTITIONS = {
    "mechanism": {
        "single_draw": ["sample0", "cold50"],
        "rejection": ["rejrand"],
        "pose_medoid": ["medoid_5", "medoid_10", "medoid_20", "cold50medoid"],
    },
    "noise": {
        "warm": ["sample0", "rejrand", "medoid_5", "medoid_10", "medoid_20"],
        "cooled": ["cold50", "cold50medoid"],
    },
}


def fit(points: dict) -> tuple:
    x = np.array([p[0] for p in points.values()], float)
    y = np.array([p[1] for p in points.values()], float)
    slope, intercept = np.polyfit(x, y, 1)
    return float(slope), float(intercept)


def predict(train: dict, test: dict) -> dict:
    slope, intercept = fit(train)
    errs = {k: round(y - (intercept + slope * x), 2) for k, (x, y) in test.items()}
    return {
        "train": sorted(train),
        "slope": round(slope, 1),
        "intercept": round(intercept, 1),
        "errors_obs_minus_pred": errs,
        "max_abs_error": round(max(abs(e) for e in errs.values()), 2),
        "mae": round(float(np.mean([abs(e) for e in errs.values()])), 2),
    }


def main() -> int:
    pts = {k: tuple(v) for k, v in json.loads((VC / "law_robustness.json").read_text())["points_9tasks"].items()}
    full = predict(pts, PROSPECTIVE)
    res = {
        "note": "S12, post hoc: leave-one-selector-family-out refits of Eq. 4; unit = arm",
        "full_fit_on_prospective": full,
        "holdout": {},
    }
    for part, fams in PARTITIONS.items():
        for fam, arms in fams.items():
            train = {k: v for k, v in pts.items() if k not in arms}
            test = {k: pts[k] for k in arms}
            if fam == "cooled":
                test.update({k: PROSPECTIVE[k] for k in COOLED_PROSPECTIVE})
            res["holdout"][f"{part}:{fam}"] = predict(train, test)
    for k, v in res["holdout"].items():
        print(
            f"{k:24s} slope {v['slope']:6.1f}  MAE {v['mae']:4.2f}  max {v['max_abs_error']:5.2f}  {v['errors_obs_minus_pred']}"
        )
    print(
        f"{'full fit -> prospective':24s} slope {full['slope']:6.1f}  MAE {full['mae']:4.2f}  max {full['max_abs_error']:5.2f}"
    )
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
