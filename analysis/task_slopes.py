#!/usr/bin/env python3
"""O2 (docs/PLAN_2026-12-07.md section 3; descriptive, post hoc): the risk law fitted separately on each VLABench task.

MEDOID_THEORY section 3 notes that select_toy's slope is about twice the 9-task slope and asks for per-task slopes before
attributing that to the time budget. For each task, the 7 law arms give (R_rel, success) points: R_rel is the mean held-out
risk of what the arm executes at that task's D3 probe decisions (analysis/medoid_risk.py estimator; cold50medoid uses the
decoupled estimator of analysis/coupling_check.py), success is the arm's closed-loop rate on that task (5 tracks, cluster).

  python analysis/task_slopes.py  ->  results/vlabench/cluster/O2_task_slopes.json
"""

from __future__ import annotations

import glob
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import build_readme as br  # noqa: E402
import coupling_check as cc  # noqa: E402
import medoid_risk as mr  # noqa: E402

ARMS = {
    "sample0": "vclu:sample0_h8",
    "rejrand": "vclu:rejrand_h8",
    "medoid_5": "vclu:medoidn5_h8",
    "cold50": "vclu:cold50_h8",
    "medoid_10": "vclu:medoidn10_h8",
    "medoid_20": "vclu:medoid_h8",
    "cold50medoid": "vclu:cold50medoid_h8",
}
OUT = ROOT / "results" / "vlabench" / "cluster" / "O2_task_slopes.json"


def fit(points: dict) -> dict:
    x = np.array([p[0] for p in points.values()])
    y = np.array([p[1] for p in points.values()])
    sl, ic = np.polyfit(x, y, 1)
    return {
        "slope": round(float(sl), 1),
        "intercept": round(float(ic), 1),
        "r": round(float(np.corrcoef(x, y)[0, 1]), 3),
        "max_abs_err": round(float(np.abs(y - (ic + sl * x)).max()), 1),
        "success_range": [round(float(y.min()), 1), round(float(y.max()), 1)],
        "risk_range": [round(float(x.min()), 3), round(float(x.max()), 3)],
    }


def task_success(rows: dict, task: str) -> list:
    """Episode successes of a task over all tracks; track 3 logs two tasks under another name, as the probe does."""
    return [v for k, v in rows.items() if mr.ALIAS_BACK.get(k[1], k[1]) == task]


def main() -> int:
    risk: dict = {}
    for f in sorted(glob.glob(str(cc.D3 / "*.npz"))):
        w = np.load(f)
        task = mr.ALIAS_BACK.get(str(w["task"]), str(w["task"]))
        ep = []
        for j in range(len(w["decisions"])):
            r = mr.decision_risks(w["warm"][j], w["stored_samples"][j], w["cold0"][j], w["cold50"][j])
            r["cold50medoid"] = cc.cold_risks(w["warm"][j], w["stored_samples"][j], w["cold50"][j])["medoid_decoupled"]
            ep.append(r)
        for a in ARMS:
            risk.setdefault(task, {}).setdefault(a, []).append(float(np.mean([e[a] for e in ep])))
    data = br.Data(json.loads((ROOT / "results" / "experiments.json").read_text()))
    res = {"per_task": {}}
    for task in sorted(risk):
        pts = {}
        for a, arm in ARMS.items():
            got = task_success(data.get(arm), task)
            if got:
                pts[a] = (float(np.mean(risk[task][a])), 100.0 * float(np.mean(got)))
        res["per_task"][task] = {
            **fit(pts),
            "n_arms": len(pts),
            "points": {a: [round(p[0], 3), round(p[1], 1)] for a, p in pts.items()},
        }
    s9 = [v["slope"] for t, v in res["per_task"].items() if t != "select_toy"]
    res["median_slope_other9"] = float(np.median(s9))
    for t, v in res["per_task"].items():
        print(f"{t:24s} slope {v['slope']:7.1f}  r {v['r']:+.3f}  success {v['success_range']}  arms {v['n_arms']}")
    print(f"median slope of the 9 tasks: {res['median_slope_other9']:.1f}")
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
