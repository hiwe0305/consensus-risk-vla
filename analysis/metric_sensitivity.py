#!/usr/bin/env python3
"""S2 (post hoc, 08/12): does the medoid depend on the arbitrary choices in its distance, and what does a mode
restriction do?  Answers a reviewer's requests (sensitivity to the rotation weight lambda; gripper; modes / KeyStone).

At every D3 probe decision (VLABench pi0.5; pool = the 20 stored samples, held-out reference = warm[10:20], the same
construction as medoid_risk.py) we select with a variant of the distance and report

  agree     share of decisions in which the variant picks the same sample as the medoid used in the paper
            (lambda = 0.05 m/rad, first h = 8 steps)
  R_rel     held-out risk of the variant's pick, always measured with the paper's distance (a common yardstick)

Variants: lambda in {0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5}; distance horizon h_d in {4, 10}; a gripper term
gamma x (share of the 8 steps with a different open/close state), gamma in {0.01, 0.05} m; and a dominant-mode rule
in the pose metric: if the set looks multimodal (KeyStone's spread statistic with tau = 0.3, computed with the pose
distance to the sample closest to the mean chunk), split it with 2-medoids and take the medoid of the larger cluster.

  python analysis/metric_sensitivity.py  ->  results/vlabench/cluster/metric_sensitivity.json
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
OUT = ROOT / "results" / "vlabench" / "cluster" / "metric_sensitivity.json"
LAMBDAS = (0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5)


def two_medoids(D: np.ndarray, iters: int = 20):
    """2-medoids on a distance matrix; init = the farthest pair. Returns (labels, larger label, its medoid index)."""
    n = len(D)
    i, j = np.unravel_index(int(np.argmax(D)), D.shape)
    med = [int(i), int(j)] if i != j else [0, min(1, n - 1)]
    for _ in range(iters):
        labels = np.argmin(D[:, med], axis=1)
        new = []
        for c in range(2):
            m = np.flatnonzero(labels == c)
            new.append(int(m[np.argmin(D[np.ix_(m, m)].sum(axis=1))]) if m.size else med[c])
        if new == med:
            break
        med = new
    labels = np.argmin(D[:, med], axis=1)
    big = int(np.bincount(labels, minlength=2).argmax())
    return labels, big, med[big]


def main() -> int:
    import medoid_risk as mr
    from flowbased_aac.ccs import _pose_distance, _gripper_open, mean_chunk

    def pair(S, lam=0.05, h=8):
        pre = np.asarray(S, float)[:, :h]
        return _pose_distance(pre[:, None], pre[None], lam, "euler")

    names = [f"lambda_{l}" for l in LAMBDAS] + ["h_4", "h_10", "gripper_0.01", "gripper_0.05", "dominant_mode"]
    acc = {g: {n: {"agree": [], "R": []} for n in names + ["medoid"]} for g in ("other9", "select_toy")}
    mode = {g: {"flagged": [], "medoid_in_big": [], "big_share": [], "R_medoid": [], "R_dom": []}
            for g in ("other9", "select_toy")}
    for f in sorted(glob.glob(str(ROOT / "data" / "cluster" / "vlabench" / "d3_probe" / "*.npz"))):
        z = np.load(f)
        g = "select_toy" if mr.ALIAS_BACK.get(str(z["task"]), str(z["task"])) == "select_toy" else "other9"
        for j in range(len(z["decisions"])):
            warm, stored = z["warm"][j], z["stored_samples"][j]
            pool, ref = np.concatenate([stored, warm[:10]]), warm[10:]
            base = float(np.mean([mr.dist(p, ref).mean() for p in pool]))
            S = pool[:20]
            R = lambda i: float(mr.dist(S[i], ref).mean()) / base
            D0 = pair(S)
            m0 = int(np.argmin(D0.sum(axis=1)))
            picks = {f"lambda_{l}": int(np.argmin(pair(S, lam=l).sum(axis=1))) for l in LAMBDAS}
            picks["h_4"] = int(np.argmin(pair(S, h=4).sum(axis=1)))
            picks["h_10"] = int(np.argmin(pair(S, h=10).sum(axis=1)))
            go = _gripper_open(S[:, :8], "absolute")
            G = (go[:, None, :] != go[None, :, :]).mean(axis=-1)
            for gam in (0.01, 0.05):
                picks[f"gripper_{gam}"] = int(np.argmin((D0 + gam * G).sum(axis=1)))
            mc, _ = mean_chunk(S, 8)
            near = int(np.argmin(mr.dist(mc, S)))
            med_pair = float(np.median(D0[np.triu_indices(20, 1)]))
            spread = float(D0[near, m0]) / (med_pair + 1e-12)
            flagged = spread >= 0.3
            dom = m0
            if flagged:
                labels, big, dom = two_medoids(D0)
                mode[g]["medoid_in_big"].append(float(labels[m0] == big))
                mode[g]["big_share"].append(float((labels == big).mean()))
                mode[g]["R_medoid"].append(R(m0)); mode[g]["R_dom"].append(R(dom))
            mode[g]["flagged"].append(float(flagged))
            picks["dominant_mode"] = dom
            acc[g]["medoid"]["agree"].append(1.0); acc[g]["medoid"]["R"].append(R(m0))
            for n, i in picks.items():
                acc[g][n]["agree"].append(float(i == m0)); acc[g][n]["R"].append(R(i))
    res = {"note": "post hoc (S2); D3 probe, pool = 20 stored samples; R_rel measured with the paper's distance",
           "groups": {}}
    for g in acc:
        res["groups"][g] = {n: {"agree": round(float(np.mean(v["agree"])), 3), "R_rel": round(float(np.mean(v["R"])), 4)}
                            for n, v in acc[g].items()}
        m = mode[g]
        res["groups"][g]["modes"] = {
            "decisions": len(m["flagged"]), "flagged_multimodal": round(float(np.mean(m["flagged"])), 3),
            "medoid_in_larger_cluster": round(float(np.mean(m["medoid_in_big"])), 3) if m["medoid_in_big"] else None,
            "larger_cluster_share": round(float(np.mean(m["big_share"])), 3) if m["big_share"] else None,
            "R_rel_flagged_medoid": round(float(np.mean(m["R_medoid"])), 4) if m["R_medoid"] else None,
            "R_rel_flagged_dominant_mode": round(float(np.mean(m["R_dom"])), 4) if m["R_dom"] else None}
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
