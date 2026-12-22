#!/usr/bin/env python3
"""S4 (post hoc, 08/12): sensitivity of the motion-preserving medoid to its path-length threshold.  Answers a
reviewer's request ("thresholds 10/20/30/50 %, path-length matching").  The registered rule of H1 (q = 0.3, chosen
offline in analysis/ampmedoid_offline.py) is untouched; this file only sweeps the threshold offline.

Variants at each stored decision (pool = samples 0-9, held-out reference = samples 10-19, as in H1-2):
  medoid    medoid of the pool (the paper's selector)
  qXX       medoid of the samples whose path length >= the XX % quantile of the pool (q30 = ampmedoid)
  matched   medoid of the samples whose path length lies within +-10 % of the pool's median path length
Reported per variant: path ratio (path of the pick / mean path of the pool) and offline R_rel (held-out risk of
the pick / mean held-out risk of the pool), mean over episodes with a 95 % episode bootstrap.

  python analysis/path_threshold.py  ->  results/robocasa/cluster/path_threshold.json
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
from flowbased_aac.ccs import _integrate_libero, _pose_distance, path_length  # noqa: E402

W = 0.05
QS = (0.1, 0.2, 0.3, 0.4, 0.5)
ARM_IDX = np.r_[0:3, 3:6, 6]
OUT = ROOT / "results" / "robocasa" / "cluster" / "path_threshold.json"


def picks(pre: np.ndarray, pl: np.ndarray, mode: str) -> dict:
    """pre (n, h, 7) metric-space trajectories, pl (n,) path lengths -> index picked by each variant."""
    D = _pose_distance(pre[:, None], pre[None], W, mode)
    med = lambda keep: int(keep[np.argmin(D[np.ix_(keep, keep)].sum(axis=1))])
    out = {"sample0": 0, "medoid": med(np.arange(len(pre)))}
    names = [f"q{int(round(100 * q))}" for q in QS] + ["matched"]
    if pl.max() < 1e-6:
        return {**out, **{k: out["medoid"] for k in names}}
    for q in QS:
        out[f"q{int(round(100 * q))}"] = med(np.flatnonzero(pl >= np.quantile(pl, q)))
    m = np.median(pl)
    band = np.flatnonzero(np.abs(pl - m) <= 0.1 * m)
    out["matched"] = med(band) if band.size else out["medoid"]
    return out


def episode(trajs, raws, h, mode, space) -> dict:
    acc: dict = {}
    for tr, raw in zip(trajs, raws):
        pre = tr[:, :h]
        pool, ref = pre[:10], pre[10:20]
        pl = path_length(raw[:10], h, space)
        R = np.array([_pose_distance(ref, p[None], W, mode).mean() for p in pool])
        for k, j in picks(pool, pl, mode).items():
            a = acc.setdefault(k, [0.0, 0.0, []])
            a[0] += pl[j]
            a[1] += pl.mean()
            a[2].append(R[j] / R.mean())
    return {k: (a[0] / max(a[1], 1e-12), float(np.mean(a[2]))) for k, a in acc.items()}


def summarise(eps: list, rng) -> dict:
    out = {}
    for k in eps[0]:
        pr = np.array([e[k][0] for e in eps])
        rr = np.array([e[k][1] for e in eps])
        bs = lambda x: np.percentile(rng.choice(x, size=(2000, len(x))).mean(axis=1), [2.5, 97.5]).round(4).tolist()
        out[k] = {"path_ratio": [round(float(pr.mean()), 4), *bs(pr)], "R_rel": [round(float(rr.mean()), 4), *bs(rr)]}
    out["episodes"] = len(eps)
    return out


def main() -> int:
    rng = np.random.default_rng(0)
    res = {"note": "post hoc (S4); offline only; q30 = the registered ampmedoid rule; closed-loop numbers are H1/H2b"}
    for h, arm in ((50, "medoid_h50"), (25, "medoid_h25")):
        eps = []
        for f in sorted(glob.glob(str(ROOT / f"data/cluster/robocasa/{arm}/*/state_bank/*.npz"))):
            if f.endswith(".tmp.npz"):
                continue
            raw = [np.clip(np.asarray(s, np.float64)[..., ARM_IDX], -1.0, 1.0) for s in np.load(f)["aac_samples"]]
            eps.append(episode([_integrate_libero(r) for r in raw], raw, h, "rotvec", "libero_delta"))
        if eps:
            res[f"robocasa_h{h}"] = summarise(eps, rng)
    vla = []
    for f in sorted(glob.glob(str(ROOT / "data/cluster/vlabench/T*/medoid_h8/*/state_bank/*.npz"))):
        if f.endswith(".tmp.npz") or "/select_toy/" in f:
            continue
        S = [np.asarray(s, np.float64)[..., :7] for s in np.load(f)["aac_samples"]]
        vla.append(episode(S, S, 8, "euler", "absolute"))
    res["vlabench_other9"] = summarise(vla, rng)
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    for g, v in res.items():
        if g == "note":
            continue
        print(f"== {g} ({v['episodes']} episodes)")
        for k in ["sample0", "medoid", *[f"q{int(round(100 * q))}" for q in QS], "matched"]:
            print(f"   {k:8s} path {v[k]['path_ratio']}  R_rel {v[k]['R_rel']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
