#!/usr/bin/env python3
"""D3: is the noise-0 output off the centre of the policy's own sample distribution, and more so on select_toy?
Pre-registered in results/experiments.json (experiment D3, with this file's sha1) BEFORE the probe ran.
The thesis claim tested: "noise shrinking selects the basin of noise = 0, not the majority mode" (docs/RESEARCH_PROGRAM.md).

Data: the D3 probe (tools/cluster/d3_render.py + d3_query.py) at ~2500 restored C0 decisions (10 episodes x 5 decisions
per (track, task) cell): warm (20 samples, standard noise), cold0 (noise x 0), cold50 (20 samples, noise x 0.5).
Metric: the medoid's pose metric (analysis/multimodality.py: position L2 + 0.05 x geodesic angle, mean over the first 8
steps; euler unwrapped around the first warm sample).

Per decision: m = medoid of the 20 warm samples; r_i = d(w_i, m) for the 19 others; q90 = 90th percentile of r_i.
  O0   = 1[d(cold0, m) > q90]                  (the noise-0 output is an outlier of the warm distribution)
  rho0 = d(cold0, m) / median(r_i)             (continuous offset; descriptive)
  O50  = 1[d(cold50[0], m) > q90]              (what the cold50 arm executes; descriptive)
If cold0 were just another draw from the warm distribution, E[O0] ~ 0.10.
Task value: D3(task) = mean of O0 over its decisions, 5 tracks pooled (T3's renamed tasks mapped back).

Registered predictions (thesis TRUE if all of P1 and P2 hold):
  P1  D3(select_toy) >= 2 x median D3(other 9 tasks)
  P2  D3(select_toy) > 0.10, with the 95% bootstrap CI (resampling episodes within the task) above 0.10
  P3  (descriptive) Spearman over the 50 (track, task) cells between D3 and medoid - cold50medoid from E2, once E2 is in
Validity (else the probe is uninformative): median pos_dev of the restored states <= 0.002 m.

  python analysis/d3_basin.py [--probe data/cluster/vlabench/d3_probe]
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path
import statistics
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "flowbased_aac"))
import multimodality as mm  # noqa: E402
from d1_calibrate import ALIAS_BACK, TASKS  # noqa: E402

OUT = ROOT / "results" / "vlabench" / "cluster" / "D3_basin.json"
SEED, NBOOT, MAX_POS_DEV = 0, 2000, 0.002


def decision(warm: np.ndarray, c0: np.ndarray, c50: np.ndarray):
    x = mm.to_metric(np.concatenate([warm, c0[None], c50[:1]], 0), "absolute")
    d = mm.pairwise(x, "absolute")
    W = d[:20, :20]; m = int(np.argmin(W.sum(1)))
    r = np.delete(W[m], m); q90 = np.quantile(r, 0.9); med = np.median(r)
    return {"O0": float(d[20, m] > q90), "rho0": float(d[20, m] / (med + 1e-9)), "O50": float(d[21, m] > q90)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--probe", default=str(ROOT / "data" / "cluster" / "vlabench" / "d3_probe"))
    args = ap.parse_args()
    rows, devs = [], []
    for f in sorted(glob.glob(os.path.join(args.probe, "*.npz"))):
        z = np.load(f, allow_pickle=False)
        task = ALIAS_BACK.get(str(z["task"]), str(z["task"])); tr = str(z["track"])
        devs += z["pos_dev"].tolist()
        for i in range(len(z["decisions"])):
            rows.append({"track": tr, "task": task, "episode": int(z["episode"]),
                         **decision(z["warm"][i], z["cold0"][i], z["cold50"][i])})
    if not rows:
        print("no probe data"); return 1
    valid = float(np.median(devs)) <= MAX_POS_DEV
    rng = np.random.default_rng(SEED)
    per_task = {}
    for t in TASKS:
        rs = [r for r in rows if r["task"] == t]
        if not rs:
            continue
        eps = sorted({(r["track"], r["episode"]) for r in rs})
        by_ep = {e: [r["O0"] for r in rs if (r["track"], r["episode"]) == e] for e in eps}
        boots = []
        for _ in range(NBOOT):
            pick = rng.integers(0, len(eps), len(eps))
            boots.append(np.mean([o for k in pick for o in by_ep[eps[k]]]))
        per_task[t] = {"D3": float(np.mean([r["O0"] for r in rs])), "ci": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                       "rho0_mean": float(np.mean([r["rho0"] for r in rs])), "O50": float(np.mean([r["O50"] for r in rs])),
                       "decisions": len(rs)}
    per_cell = {f"{tr}/{t}": float(np.mean(v)) for tr in ["T1", "T2", "T3", "T4", "T6"] for t in TASKS
                if (v := [r["O0"] for r in rows if r["task"] == t and r["track"] == tr])}
    toy = per_task.get("select_toy", {}); med = statistics.median(v["D3"] for t, v in per_task.items() if t != "select_toy")
    p1 = toy.get("D3", 0) >= 2 * med; p2 = toy.get("D3", 0) > 0.10 and toy.get("ci", [0])[0] > 0.10
    res = {"decisions": len(rows), "median_pos_dev_m": float(np.median(devs)), "valid": valid, "per_task": per_task,
           "per_cell": per_cell, "median_D3_other9": med, "P1": bool(p1), "P2": bool(p2),
           "verdict": ("probe KHÔNG hợp lệ (khôi phục trạng thái lệch)" if not valid else
                       "ĐÚNG dự đoán (P1 và P2)" if p1 and p2 else "SAI dự đoán")}
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    for t, v in per_task.items():
        print(f"{t:22s} D3 {v['D3']:.3f} [{v['ci'][0]:.3f}; {v['ci'][1]:.3f}]  rho0 {v['rho0_mean']:.2f}  O50 {v['O50']:.3f}  n {v['decisions']}")
    print(f"median other 9: {med:.3f}; P1 {p1}, P2 {p2}; median pos_dev {np.median(devs) * 1000:.2f} mm -> {res['verdict']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
