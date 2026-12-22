#!/usr/bin/env python3
"""H1-2 (docs/PLAN_2026-12-06.md, gate 0): pick the motion-preserving medoid variant OFFLINE, by a rule fixed before the
first run of this script.

Per decision, from the 20 samples a bank stores: pool = samples[0:10] (selection), reference = samples[10:20] (held
out), as in analysis/robocasa_risk.py (not imported: that file is frozen).
  path ratio  = sum_d path(pick_d) / sum_d mean_{p in pool} path(p)        (per episode, then mean over episodes)
  R_rel       = mean_{r in ref} d(pick, r) / mean_{p in pool} mean_{r in ref} d(p, r)
Benchmarks: VLABench C0 medoid_h8 banks (h = 8, absolute, euler; 9 non-toy tasks for the rule, toy reported) and
RoboCasa B1 medoid_h50 banks (h = 50, libero_delta: arm dims clipped to [-1, 1], integrated; rotvec).
Path length: flowbased_aac.ccs.path_length (absolute: between consecutive targets; libero_delta: from the current pose).

Candidates (each returns a real sample of the pool; if every path < 1e-6 m, all fall back to the plain medoid):
  medoid      reference: argmin_j sum_k d(j, k)
  V1 upper    medoid among the samples with path >= median(path)
  V2 band40   medoid among the samples with path >= 40th percentile of path
  V2 band30   medoid among the samples with path >= 30th percentile of path
  V3 pen05    argmin_j  z(D_j) + 0.5 |z(log path_j)|,  D_j = mean_k d(j, k), z within the pool
  V3 pen10    same with weight 1.0

RULE (written before the first run, 06/12/2026):
  1. A variant PASSES if its path ratio is in [0.97, 1.05] on BOTH VLABench (9 tasks) and RoboCasa (all 5 tasks), AND its
     VLABench R_rel (9 tasks) <= R_rel(medoid) + 0.03 (about -1.3 points by the VLABench risk law).
  2. Among passing variants, the lowest VLABench R_rel wins; differences < 0.005 go to the simpler one, in the order
     V1 upper < V2 band40 < V2 band30 < V3 pen05 < V3 pen10.
  3. No variant passes -> H1 stops offline (no GPU), winner = null.

  python analysis/ampmedoid_offline.py   ->  results/robocasa/cluster/H1_offline.json
"""

from __future__ import annotations

import glob
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "flowbased_aac"))
from flowbased_aac.ccs import _integrate_libero, _pose_distance, path_length  # noqa: E402

W = 0.05
ARM_IDX = np.r_[0:3, 3:6, 6]
ORDER = ["V1_upper", "V2_band40", "V2_band30", "V3_pen05", "V3_pen10"]


def _z(x):
    sd = x.std()
    return np.zeros_like(x) if sd < 1e-9 else (x - x.mean()) / sd


def choose(pre: np.ndarray, pl: np.ndarray, mode: str) -> dict:
    """pre (n, h, 7) trajectories in metric space, pl (n,) path lengths -> index per candidate."""
    D = _pose_distance(pre[:, None], pre[None], W, mode)  # (n, n)
    med = lambda keep: int(keep[np.argmin(D[np.ix_(keep, keep)].sum(axis=1))])
    allk = np.arange(len(pre))
    out = {"sample0": 0, "medoid": med(allk)}
    if pl.max() < 1e-6:
        return {**out, **{k: out["medoid"] for k in ORDER}}
    out["V1_upper"] = med(np.flatnonzero(pl >= np.median(pl)))
    out["V2_band40"] = med(np.flatnonzero(pl >= np.quantile(pl, 0.4)))
    out["V2_band30"] = med(np.flatnonzero(pl >= np.quantile(pl, 0.3)))
    Dm = D.sum(axis=1) / max(len(pre) - 1, 1)
    zl = np.abs(_z(np.log(pl + 1e-6)))
    out["V3_pen05"] = int(np.argmin(_z(Dm) + 0.5 * zl))
    out["V3_pen10"] = int(np.argmin(_z(Dm) + 1.0 * zl))
    return out


def episode_stats(trajs, raws, h, mode, space) -> dict:
    """trajs: list of (20, T, 7) metric-space samples; raws: same samples in action space (for path_length)."""
    acc: dict = {}
    for tr, raw in zip(trajs, raws):
        pre = tr[:, :h]
        pool, ref = pre[:10], pre[10:20]
        pl = path_length(raw[:10], h, space)
        R = np.array([_pose_distance(ref, p[None], W, mode).mean() for p in pool])
        for k, j in choose(pool, pl, mode).items():
            a = acc.setdefault(k, [0.0, 0.0, []])
            a[0] += pl[j]; a[1] += pl.mean(); a[2].append(R[j] / R.mean())
    return {k: (a[0] / a[1], float(np.mean(a[2]))) for k, a in acc.items()}


def summarise(eps: list, rng) -> dict:
    out = {}
    for k in eps[0]:
        pr = np.array([e[k][0] for e in eps]); rr = np.array([e[k][1] for e in eps])
        bs = lambda x: np.percentile(rng.choice(x, size=(2000, len(x))).mean(axis=1), [2.5, 97.5]).round(4).tolist()
        out[k] = {"path_ratio": [round(float(pr.mean()), 4), *bs(pr)], "R_rel": [round(float(rr.mean()), 4), *bs(rr)]}
    out["episodes"] = len(eps)
    return out


def main() -> int:
    rng = np.random.default_rng(0)
    vla, toy, rc = [], [], []
    for f in sorted(glob.glob(str(ROOT / "data/cluster/vlabench/T*/medoid_h8/*/state_bank/*.npz"))):
        if f.endswith(".tmp.npz"):
            continue
        S = [np.asarray(s, np.float64)[..., :7] for s in np.load(f)["aac_samples"]]
        (toy if "/select_toy/" in f else vla).append(episode_stats(S, S, 8, "euler", "absolute"))
    for f in sorted(glob.glob(str(ROOT / "data/cluster/robocasa/medoid_h50/*/state_bank/*.npz"))):
        raw = [np.clip(np.asarray(s, np.float64)[..., ARM_IDX], -1.0, 1.0) for s in np.load(f)["aac_samples"]]
        rc.append(episode_stats([_integrate_libero(r) for r in raw], raw, 50, "rotvec", "libero_delta"))
    res = {"vlabench_other9": summarise(vla, rng), "vlabench_toy": summarise(toy, rng), "robocasa": summarise(rc, rng)}
    v, r = res["vlabench_other9"], res["robocasa"]
    passing = [k for k in ORDER
               if 0.97 <= v[k]["path_ratio"][0] <= 1.05 and 0.97 <= r[k]["path_ratio"][0] <= 1.05
               and v[k]["R_rel"][0] <= v["medoid"]["R_rel"][0] + 0.03]
    winner = None
    if passing:
        best = min(v[k]["R_rel"][0] for k in passing)
        winner = next(k for k in ORDER if k in passing and v[k]["R_rel"][0] < best + 0.005)
    res["rule"] = {"passing": passing, "winner": winner}
    for g in ("vlabench_other9", "vlabench_toy", "robocasa"):
        print(f"== {g} ({res[g]['episodes']} episodes)")
        for k in ["sample0", "medoid", *ORDER]:
            print(f"   {k:10s} path {res[g][k]['path_ratio']}  R_rel {res[g][k]['R_rel']}")
    print("rule:", res["rule"])
    (ROOT / "results/robocasa/cluster/H1_offline.json").write_text(json.dumps(res, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
