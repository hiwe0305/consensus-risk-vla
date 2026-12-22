#!/usr/bin/env python3
"""S16 (post hoc, 19/12/2026): both branched-rollout panels on the same states.

Figure 6a (within-state slope) uses the 519 states of the nine regular tasks; Figure 6b (cross-fitted oracle headroom
and its dispersion halves) uses all 579 clean states of the ten tasks. A pre-submission review asked for both results
on one set. This script reports each quantity on both sets with the frozen estimators of analysis/q_branch.py:
  headroom H = cross-fitted oracle - pose medoid; G = pose medoid - random candidate (per decision, points)
  dispersion halves fixed on all 598 planned states within each (track, task) cell, as registered
  within-state slope per decision = 100 * fe_slope(success, in-sample R_rel) / slope inflation (D3 calibration),
  i.e. Q1b's B1 divided by T_C0 (points per unit held-out R_rel, one decision)
Bootstrap over states (q_branch.boot, seed and replicates as registered).

  python analysis/branch_subsets.py  ->  results/branch_subsets.json
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import q_branch as qb  # noqa: E402

OUT = ROOT / "results" / "branch_subsets.json"


def nine_mask(tasks) -> np.ndarray:
    return np.array([str(t) != "select_toy" for t in tasks])


def headroom_stats(y: np.ndarray, pick: np.ndarray, high: np.ndarray, mask: np.ndarray, reps: int = qb.REPS) -> dict:
    """Oracle headroom, medoid gain over random, and the dispersion-half difference on the masked states (fractions)."""
    y, pick, high = y[mask], pick[mask], high[mask]
    n = len(y)
    v = qb.values(y, pick)
    h = qb.crossfit_oracle(y) - v["med"]
    g = v["med"] - v["rand"]
    out = {
        "n": int(n),
        "H": {"est": float(h.mean()), "ci": qb.boot(lambda ix: h[ix].mean(), n, reps)},
        "G": {"est": float(g.mean()), "ci": qb.boot(lambda ix: g[ix].mean(), n, reps)},
    }
    if high.any() and (~high).any():
        hb = qb.headroom_by_half(h, high, reps)
        out["H_dispersed"] = hb["dispersed"]["est"]
        out["H_concentrated"] = hb["concentrated"]["est"]
        out["H_difference"] = hb["difference"]
    return out


def slope_stats(y: np.ndarray, samples: np.ndarray, mask: np.ndarray, inflation: float, reps: int = qb.REPS) -> dict:
    """Within-state slope of candidate success on corrected in-sample R_rel, points per unit, one decision."""
    y9 = y[mask].mean(axis=2)
    r, _, _ = qb.rel_and_halves(samples[mask], np.random.default_rng(qb.SEED))
    n = len(y9)
    f = lambda ix: 100 * qb.fe_slope(y9[ix], r[ix]) / inflation  # noqa: E731
    return {"n": int(n), "est": float(f(np.arange(n))), "ci": qb.boot(f, n, reps)}


def main() -> int:
    z, keep, y, *_ = qb.load_results(qb.WORK / "q_states.npz", qb.WORK / "results")
    pick = z["pick"][keep]
    cell = np.array([f"{t}/{k}" for t, k in zip(z["track"], z["task"])])
    high = qb.dispersion_half(qb.consensus_distances(z["samples"]).mean(axis=1), cell)[keep]
    nine = nine_mask(z["task"][keep])
    allm = np.ones(len(keep), bool)
    infl = json.loads(qb.CALIB.read_text())["slope_inflation"]
    samples = z["samples"][keep]

    def scaled(d):
        out = {"n": d["n"]}
        for k in ("H", "G"):
            out[k] = [round(100 * d[k]["est"], 2)] + [round(100 * c, 2) for c in d[k]["ci"]]
        if "H_difference" in d:
            out["H_dispersed"] = round(100 * d["H_dispersed"], 2)
            out["H_concentrated"] = round(100 * d["H_concentrated"], 2)
            out["H_difference"] = [round(100 * d["H_difference"]["est"], 2)] + [
                round(100 * c, 2) for c in d["H_difference"]["ci"]
            ]
        return out

    def sl(d):
        return {"n": d["n"], "slope_per_decision": [round(d["est"], 2)] + [round(c, 2) for c in d["ci"]]}

    res = {
        "note": "post hoc (S16, 19/12/2026); points; headroom and slope on the same state sets",
        "slope_inflation": infl,
        "nine_tasks_519": {
            **scaled(headroom_stats(y, pick, high, nine)),
            **{"slope": sl(slope_stats(y, samples, nine, infl))},
        },
        "ten_tasks_579": {
            **scaled(headroom_stats(y, pick, high, allm)),
            **{"slope": sl(slope_stats(y, samples, allm, infl))},
        },
    }
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
