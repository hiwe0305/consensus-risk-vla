#!/usr/bin/env python3
"""K1 and M2 (results/experiments.json): held-out risk at the K1 probe and the registered verdicts.

K1 probe (tools/cluster/kprobe_query.py): at the ~2,500 restored C0 decisions, a pool of 20 pi0.5 samples (absolute and
normalised actions, seed 0) and 20 held-out reference samples (seed 1). Per decision, from the pool:
  medoid     rank_select.consensus_order(pool, 8)[0]   (= the medoid_h8 arm)
  keystone   ccs.select_keystone(pool_norm)            (= the keystone_h8 arm: normalised space, whole chunk)
  rank17     rank_select.consensus_order(pool, 8)[17]  (= the rank17_h8 arm)
  sample0    pool[0]
R(x) = mean_{r in ref} d(x, r) (medoid_risk.dist), R_rel = R / mean_{p in pool} R(p). Episode means over the nine
non-select_toy tasks (select_toy reported apart), bootstrap over episodes.

K1 prediction: keystone_h8 - medoid_h8 (nine tasks, cluster) = SLOPE x (R_rel(keystone) - R_rel(medoid)), SLOPE = -43.36.
K1 verdict (primary): FOLLOWS if the prediction lies inside the 95% CI of the observed paired difference, BELOW if the
CI lies entirely below it, ABOVE if entirely above; secondary: within +-3 points (M1/W1/P3 band). Validity (as M1's
V1): the K1-probe medoid R_rel within 0.015 of the D3 value 0.7317, else no prediction is made.
M2 prediction (registered before this probe, from the D3 probe, analysis/rank_risk.py): rank17_h8 success on the nine
tasks 12.62% (linear; R_rel 1.3059), alternative 17.12% (log-linear fit on the same seven arms). Verdict: LINEAR if
within 12.62 +- 3, FLATTENS if above 15.62, STEEPER if below 9.62. The K1-probe R_rel of rank17 is reported, not used.

  python analysis/keystone_probe.py [--probe data/cluster/vlabench/k_probe]  ->  results/vlabench/cluster/k1_m2.json
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "flowbased_aac"))
OUT = ROOT / "results" / "vlabench" / "cluster" / "k1_m2.json"
SLOPE, INTERCEPT = -43.36, 69.24  # law_robustness.json fit_9tasks
M2_LINEAR, M2_LOGLIN, M2_BAND = 12.62, 17.12, 3.0  # rank_risk.json, rank 17
K1_BAND = 3.0
D3_MEDOID_R, VALID_TOL = 0.7317, 0.015  # validity: the K1 probe must reproduce the D3 medoid risk (as M1's V1)
SELECTORS = ("medoid", "keystone", "rank17", "sample0")
N_BOOT = 2000


def picks(pool: np.ndarray, pool_norm: np.ndarray) -> dict:
    from flowbased_aac.ccs import select_keystone
    from flowbased_aac.rank_select import consensus_order

    order = consensus_order(pool, 8)
    return {
        "medoid": int(order[0]),
        "keystone": int(select_keystone(pool_norm)["index"]),
        "rank17": int(order[17]),
        "sample0": 0,
    }


def decision_risk(pool: np.ndarray, pool_norm: np.ndarray, ref: np.ndarray, dist) -> dict:
    base = float(np.mean([dist(p, ref).mean() for p in pool]))
    return {k: float(dist(pool[i], ref).mean()) / base for k, i in picks(pool, pool_norm).items()}


def k1_verdict(pred: float, diff: float, lo: float, hi: float) -> str:
    return "FOLLOWS" if lo <= pred <= hi else ("BELOW" if hi < pred else "ABOVE")


def m2_verdict(success: float) -> str:
    if abs(success - M2_LINEAR) <= M2_BAND:
        return "LINEAR"
    return "FLATTENS" if success > M2_LINEAR + M2_BAND else "STEEPER"


def main() -> int:
    import build_readme as br
    import medoid_risk as mr

    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", default=str(ROOT / "data" / "cluster" / "vlabench" / "k_probe"))
    args = ap.parse_args()
    eps = {g: {k: [] for k in SELECTORS} for g in ("nine", "select_toy")}
    n_dec = 0
    for f in sorted(glob.glob(str(Path(args.probe) / "*.npz"))):
        if ".tmp." in f:
            continue
        z = np.load(f)
        g = "select_toy" if mr.ALIAS_BACK.get(str(z["task"]), str(z["task"])) == "select_toy" else "nine"
        per = {k: [] for k in SELECTORS}
        for j in range(len(z["decisions"])):
            r = decision_risk(
                np.asarray(z["pool"][j], float),
                np.asarray(z["pool_norm"][j], float),
                np.asarray(z["ref"][j], float),
                mr.dist,
            )
            for k in SELECTORS:
                per[k].append(r[k])
            n_dec += 1
        for k in SELECTORS:
            eps[g][k].append(float(np.mean(per[k])))
    if not eps["nine"]["medoid"]:
        print(f"no probe files in {args.probe}")
        return 1
    rng = np.random.default_rng(0)
    out = {"decisions": n_dec, "episodes_nine": len(eps["nine"]["medoid"])}
    for g, d in eps.items():
        a = {k: np.array(v) for k, v in d.items()}
        idx = rng.integers(0, len(a["medoid"]), size=(N_BOOT, len(a["medoid"])))
        out[g] = {k: round(float(v.mean()), 4) for k, v in a.items()}
        dk = a["keystone"] - a["medoid"]
        b = dk[idx].mean(axis=1)
        out[g]["delta_R_keystone"] = [
            round(float(dk.mean()), 4),
            round(float(np.percentile(b, 2.5)), 4),
            round(float(np.percentile(b, 97.5)), 4),
        ]
    pred = SLOPE * out["nine"]["delta_R_keystone"][0]
    valid = abs(out["nine"]["medoid"] - D3_MEDOID_R) <= VALID_TOL
    out["K1"] = {
        "validity": {"medoid_R": out["nine"]["medoid"], "d3": D3_MEDOID_R, "tol": VALID_TOL, "ok": valid},
        "predicted_diff": round(pred, 2),
        "band": [round(pred - K1_BAND, 2), round(pred + K1_BAND, 2)],
    }
    out["M2"] = {
        "predicted_linear": M2_LINEAR,
        "predicted_loglinear": M2_LOGLIN,
        "R_rel_rank17_k1_probe": out["nine"]["rank17"],
    }

    reg = json.loads((ROOT / "results" / "experiments.json").read_text())
    data = br.Data(reg)
    nine = {"exclude_tasks": ["select_toy"]}
    try:
        c = br.compare(data, "vclu:keystone_h8", "vclu:medoid_h8", nine)
    except Exception:  # arm not run yet
        c = None
    if c and c["n"] == 2210 and valid:
        out["K1"].update(
            {
                "observed": [round(c["diff"], 2), round(c["lo"], 2), round(c["hi"], 2)],
                "n": c["n"],
                "verdict": k1_verdict(pred, c["diff"], c["lo"], c["hi"]),
                "within_band": abs(c["diff"] - pred) <= K1_BAND,
            }
        )
    try:
        r17 = data.get("vclu:rank17_h8")
    except Exception:
        r17 = None
    if r17:
        keys = [k for k in r17 if k[1] != "select_toy"]
        if len(keys) == 2210:
            s = 100 * float(np.mean([r17[k] for k in keys]))
            out["M2"].update({"observed": round(s, 2), "n": len(keys), "verdict": m2_verdict(s)})
            for base in ("medoid_h8", "sample0_h8"):
                cc = br.compare(data, "vclu:rank17_h8", f"vclu:{base}", nine)
                out["M2"][f"diff_vs_{base}"] = [round(cc["diff"], 2), round(cc["lo"], 2), round(cc["hi"], 2)]
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
