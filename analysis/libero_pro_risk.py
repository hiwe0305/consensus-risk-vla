#!/usr/bin/env python3
"""L4 / X2 (registered in results/experiments.json before any episode): risk-success slope on the LIBERO-PRO object and
environment suites, for pi0.5 (libclu), pi0 (libpi0) and GR00T N1.7 (libgroot).

Same construction as L3 (analysis/libero_risk.py, R1 of analysis/robocasa_risk.py; both imported, not modified): from
the 20 samples each sample0_h8 bank stores per decision, pool = samples[0:10], reference = samples[10:20],
dR = R_rel(sample0) - R_rel(medoid_10), h = 8, libero_delta integration, rotvec. Gain = medoid_h8 - sample0_h8 paired by
episode over both suites (1000 pairs, CI stratified by suite x task). Criteria (per policy):
  V   sample0_h8 success (pooled) in [20; 97]%
  S1  the VLABench pi0.5 slope (-47.3, R1 construction, 9 tasks) is rejected if CI upper end < 47.3 * dR
  S2  matches the shallow LIBERO slope if 11.9 * dR (L3a) or 16.5 * dR (L3b) lies inside the CI
X2 adds V0: GR00T sample0_h16 on clean LIBERO-10 >= 83% (step 2 runs only if it holds).

  python analysis/libero_pro_risk.py [--runs libclu,libpi0,libgroot]  ->  results/libero/L4_X2_risk.json
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
OUT = ROOT / "results" / "libero" / "L4_X2_risk.json"
SUITES = ("libero_10_object", "libero_10_env")
VLA_SLOPE = 47.3
SHALLOW = {"L3a_11.9": 11.9, "L3b_16.5": 16.5}
BANKS = {
    "libclu": ROOT / "data" / "cluster" / "libero",
    "libpi0": ROOT / "data" / "cluster" / "libero_pi0",
    "libgroot": ROOT / "data" / "cluster" / "libero_groot",
}


def grade(c: dict, dR: float, v_range=(20, 97)) -> dict:
    """Registered criteria V / S1 / S2 and the implied slope -gain / dR (CI ignores the small uncertainty of dR)."""
    if not dR > 0:
        raise ValueError(f"dR must be positive, got {dR}")
    pred = {k: round(s * dR, 2) for k, s in SHALLOW.items()}
    return {
        "V": bool(v_range[0] <= c["rb"] <= v_range[1]),
        "S1": {"threshold": round(VLA_SLOPE * dR, 2), "ci_hi": c["hi"], "pass": bool(c["hi"] < VLA_SLOPE * dR)},
        "S2": {
            "predicted": pred,
            "ci": [c["lo"], c["hi"]],
            "pass": any(c["lo"] <= v <= c["hi"] for v in pred.values()),
        },
        "implied_slope": round(-c["diff"] / dR, 1),
        "implied_slope_ci": [round(-c["hi"] / dR, 1), round(-c["lo"] / dR, 1)],
    }


def main() -> int:
    import build_readme as br
    import libero_risk as lr
    import robocasa_risk as rr

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="libclu,libpi0,libgroot")
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    data = br.Data(json.loads((ROOT / "results" / "experiments.json").read_text()))
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    res["note"] = "L4/X2, registered criteria; dR from the sample0_h8 banks of both PRO suites"
    for run in args.runs.split(","):
        per = {}
        for su in SUITES:
            d = rr.collect(lr.libero_banks("sample0_h8", BANKS[run] / su), {"h8": (8, "rotvec")})["h8"]
            if d:
                per[su] = d
        if len(per) < len(SUITES):
            print(f"{run}: banks missing for {set(SUITES) - set(per)}, skipped")
            continue
        diffs = list(itertools.chain(*[np.subtract(per[s]["sample0"], per[s]["medoid_10"]) for s in SUITES]))
        dR = rr.boot(diffs, rng)
        c = br.compare(data, f"{run}:medoid_h8", f"{run}:sample0_h8", {"suites": list(SUITES)})
        if c is None:
            print(f"{run}: no paired episodes, skipped")
            continue
        out = {
            "episodes_banked": len(diffs),
            "dR_sample0_minus_medoid10": dR,
            "dR_per_suite": {s: rr.boot(np.subtract(per[s]["sample0"], per[s]["medoid_10"]), rng) for s in SUITES},
            "gain": {k: c[k] for k in ("n", "diff", "lo", "hi", "p", "ra", "rb")},
            "gain_per_suite": {
                s: {
                    k: v
                    for k, v in (
                        br.compare(data, f"{run}:medoid_h8", f"{run}:sample0_h8", {"suites": [s]}) or {}
                    ).items()
                }
                for s in SUITES
            },
            **grade(c, dR[0]),
        }
        res[run] = out
        print(run, json.dumps({k: v for k, v in out.items() if k not in ("dR_per_suite", "gain_per_suite")}))
    v0 = ROOT / "results" / "libero" / "cluster_groot" / "libero_10" / "sample0_h16" / "summary.json"
    if v0.exists():
        s = json.loads(v0.read_text())
        res["X2_V0"] = {
            "episodes": s["total_episodes"],
            "success": round(100 * s["success_rate"], 1),
            "pass": 100 * s["success_rate"] >= 83,
        }
        print("X2 V0", res["X2_V0"])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
