#!/usr/bin/env python3
"""S6 (post hoc, 09/12/2026, descriptive): offline check of the motion-shrinkage proposition (paper, Appendix
app:shrinkage).

Proposition (squared Euclidean distance on position trajectories from a common start). For samples x_1..x_n with mean
xbar and path length L(x) = sum_t ||x_t - x_{t-1}||: (i) the medoid under the squared distance is the sample nearest
xbar; (ii) L(xbar) <= mean_j L(x_j), with equality iff at each step all non-zero increments point the same way;
(iii) L(x_m) <= L(xbar) + 2 sqrt(h) ||x_m - xbar||. So the medoid inherits the mean's shrinkage when the step directions
of the samples disagree.

Reported per benchmark, as ratios to the mean path of the 20 samples (ratio of sums per episode, then the mean over
episodes): the mean trajectory (the Jensen ratio of (ii)), the medoid under the squared position distance, and the
medoid under the paper's distance d (lambda = 0.05, rotation included). Positions in the metric space of each benchmark
(VLABench: absolute targets, path without the jump from the current pose; LIBERO / RoboCasa: integrated libero_delta,
first step included). Also the share of decisions where bound (iii) holds (must be 100%).

  python analysis/shrinkage_check.py  ->  results/shrinkage_check.json
"""

from __future__ import annotations

import glob
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "flowbased_aac"))
from flowbased_aac.ccs import _integrate_libero, _pose_distance  # noqa: E402

W = 0.05
ARM_IDX = np.r_[0:3, 3:6, 6]
OUT = ROOT / "results" / "shrinkage_check.json"


def path(P: np.ndarray, include_start: bool = True) -> np.ndarray:
    """P (n, h, 3) positions -> (n,) path length; include_start: the trajectory starts at the origin."""
    P = np.asarray(P, float)
    if include_start:
        P = np.concatenate([np.zeros_like(P[:, :1]), P], axis=1)
    return np.linalg.norm(np.diff(P, axis=1), axis=-1).sum(axis=1)


def medoid_sq(P: np.ndarray) -> int:
    X = np.asarray(P, float).reshape(len(P), -1)
    D = ((X[:, None] - X[None]) ** 2).sum(-1)
    return int(np.argmin(D.sum(axis=1)))


def decision(traj: np.ndarray, h: int, mode: str, include_start: bool) -> tuple:
    """traj (20, T, 7) metric-space trajectories -> path sums (mean of samples, mean traj, sq medoid, d medoid), bound ok."""
    pre = traj[:, :h]
    P = pre[..., :3]
    L = path(P, include_start)
    xbar = P.mean(axis=0)
    m_sq = medoid_sq(P)
    m_d = int(np.argmin(_pose_distance(pre[:, None], pre[None], W, mode).sum(axis=1)))
    lbar = path(xbar[None], include_start)[0]
    ok = L[m_sq] <= lbar + 2 * np.sqrt(h) * np.linalg.norm(P[m_sq] - xbar) + 1e-9
    return L.mean(), lbar, L[m_sq], L[m_d], bool(ok)


def summarise(eps: list, rng) -> dict:
    a = np.array([[e[1] / e[0], e[2] / e[0], e[3] / e[0]] for e in eps])
    ci = lambda x: [
        round(float(x.mean()), 3),
        *np.percentile(rng.choice(x, (2000, len(x))).mean(1), [2.5, 97.5]).round(3).tolist(),
    ]
    return {
        "episodes": len(eps),
        "mean_trajectory": ci(a[:, 0]),
        "medoid_squared": ci(a[:, 1]),
        "medoid_paper_d": ci(a[:, 2]),
        "bound_iii_holds": round(float(np.mean([e[4] for e in eps])), 4),
    }


def run(files, load, h, mode, include_start) -> list:
    eps = []
    for f in files:
        if f.endswith(".tmp.npz"):
            continue
        d = [decision(t, h, mode, include_start) for t in load(np.load(f, allow_pickle=False)["aac_samples"])]
        s = np.array([x[:4] for x in d]).sum(axis=0)
        eps.append((*s, all(x[4] for x in d)))
    return eps


def main() -> int:
    rng = np.random.default_rng(0)
    vla = lambda S: [np.asarray(s, np.float64)[..., :7] for s in S]
    lib = lambda S: [_integrate_libero(np.clip(np.asarray(s, np.float64)[..., :7], -1, 1)) for s in S]
    rc = lambda S: [_integrate_libero(np.clip(np.asarray(s, np.float64)[..., ARM_IDX], -1, 1)) for s in S]
    g = lambda p: sorted(glob.glob(str(ROOT / "data" / "cluster" / p)))
    groups = {
        "vlabench_pi05_h8": (
            [f for f in g("vlabench/T*/medoid_h8/*/state_bank/*.npz") if "/select_toy/" not in f],
            vla,
            8,
            "euler",
            False,
        ),
        "libero_pi05_h8": (g("libero/libero_10/sample0_h8/state_bank/*.npz"), lib, 8, "rotvec", True),
        "robocasa_pi05_h25": (g("robocasa/medoid_h25/*/state_bank/*.npz"), rc, 25, "rotvec", True),
        "robocasa_pi05_h50": (g("robocasa/medoid_h50/*/state_bank/*.npz"), rc, 50, "rotvec", True),
    }
    res = {"note": "S6, post hoc, descriptive: path length relative to the mean path of the 20 samples"}
    for k, (files, load, h, mode, inc) in groups.items():
        res[k] = summarise(run(files, load, h, mode, inc), rng)
        print(k, json.dumps(res[k]), flush=True)
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
