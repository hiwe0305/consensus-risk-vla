#!/usr/bin/env python3
"""M2 prediction source (results/experiments.json): held-out risk of the k-th most central sample, D3 probe.

At every D3 probe decision (VLABench pi0.5; the construction of metric_sensitivity.py / S2): pool = the 20 stored
samples, held-out reference = warm[10:20], base = mean risk of the 30 warm pool samples (medoid_risk.py). The samples
are ordered by summed distance to the other 19 (rank_select.consensus_order, h = 8, lambda = 0.05; rank 0 = the medoid)
and R_rel of every rank is reported, nine non-select_toy tasks and select_toy apart, with an episode bootstrap CI.

Predicted success of an arm that always executes the rank-k sample, from the risk-success relation (law_robustness.json
fit_9tasks): linear  S = 69.24 - 43.36 R;  log-linear (same seven arms)  ln S = a + b R.

  python analysis/rank_risk.py  ->  results/vlabench/cluster/rank_risk.json
"""

from __future__ import annotations

import glob
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "flowbased_aac"))
OUT = ROOT / "results" / "vlabench" / "cluster" / "rank_risk.json"
LAW = ROOT / "results" / "vlabench" / "cluster" / "law_robustness.json"
N_BOOT = 2000


def loglinear_fit(points: dict) -> tuple:
    R = np.array([v[0] for v in points.values()], float)
    S = np.array([v[1] for v in points.values()], float)
    b, a = np.polyfit(R, np.log(S), 1)
    return float(a), float(b)


def main() -> int:
    import medoid_risk as mr
    from flowbased_aac.rank_select import consensus_order

    acc = {"other9": [], "select_toy": []}
    for f in sorted(glob.glob(str(ROOT / "data" / "cluster" / "vlabench" / "d3_probe" / "*.npz"))):
        z = np.load(f)
        g = "select_toy" if mr.ALIAS_BACK.get(str(z["task"]), str(z["task"])) == "select_toy" else "other9"
        ep = []
        for j in range(len(z["decisions"])):
            warm, stored = z["warm"][j], z["stored_samples"][j]
            pool, ref = np.concatenate([stored, warm[:10]]), warm[10:]
            base = float(np.mean([mr.dist(p, ref).mean() for p in pool]))
            S = np.asarray(stored, float)
            order = consensus_order(S, 8)
            ep.append([float(mr.dist(S[i], ref).mean()) / base for i in order])
        acc[g].append(np.mean(ep, axis=0))
    law = json.loads(LAW.read_text())
    lin = law["fit_9tasks"]
    pts = law["points_9tasks"]
    rng = np.random.default_rng(0)
    res = {
        "note": "D3 probe; pool = 20 stored samples ordered by consensus (rank 0 = medoid); R_rel with the paper's "
        "distance, base = 30 warm pool samples",
        "law_linear": lin,
        "groups": {},
    }
    for g, eps in acc.items():
        a = np.array(eps)
        idx = rng.integers(0, len(a), size=(N_BOOT, len(a)))
        boot = a[idx].mean(axis=1)
        res["groups"][g] = {
            "episodes": len(a),
            "R_rel": [round(float(x), 4) for x in a.mean(axis=0)],
            "ci_lo": [round(float(x), 4) for x in np.percentile(boot, 2.5, axis=0)],
            "ci_hi": [round(float(x), 4) for x in np.percentile(boot, 97.5, axis=0)],
        }
    la, lb = loglinear_fit(pts)
    res["law_loglinear"] = {"a": round(la, 4), "b": round(lb, 4), "arms": sorted(pts)}
    r = res["groups"]["other9"]["R_rel"]
    res["predicted_success_other9"] = {
        f"rank{k}": {
            "linear": round(lin["intercept"] + lin["slope"] * r[k], 2),
            "loglinear": round(float(np.exp(la + lb * r[k])), 2),
        }
        for k in range(len(r))
    }
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
