#!/usr/bin/env python3
"""S13 (post hoc, 18/12/2026, descriptive): how often does Proposition 3's sufficient condition certify contraction?

Combining (ii) and (iii) of the shrinkage proposition: with cancellation gap C = mean_j L(x_j) - L(xbar) >= 0, any
trajectory x_m satisfies L(x_m) <= mean_j L(x_j) - C + 2 sqrt(h) ||x_m - xbar||_F, so it is certified shorter than the
average sample whenever C > 2 sqrt(h) ||x_m - xbar||_F (sufficient, not necessary). A reviewer showed that a medoid need
not contract (1-D example 0, 1, 1.1), so we measure, per decision of the stored 20-sample banks:
  certified  - share of decisions where the condition holds for the medoid (squared distance / paper's d, Eq. 1);
  contracted - share where the medoid's prefix path is actually shorter than the average sample's;
  gap_ratio  - median of C / (2 sqrt(h) ||x_m - xbar||_F) (> 1 means certified).
Same banks, metric spaces and prefixes as S6 (analysis/shrinkage_check.py, imported, not modified).

  python analysis/shrinkage_condition.py  ->  results/shrinkage_condition.json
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
import shrinkage_check as sc  # noqa: E402
from flowbased_aac.ccs import _integrate_libero, _pose_distance  # noqa: E402

OUT = ROOT / "results" / "shrinkage_condition.json"


def decision(traj: np.ndarray, h: int, mode: str, include_start: bool) -> dict:
    pre = traj[:, :h]
    P = pre[..., :3]
    L = sc.path(P, include_start)
    xbar = P.mean(axis=0)
    C = L.mean() - sc.path(xbar[None], include_start)[0]
    out = {}
    for name, m in (
        ("squared", sc.medoid_sq(P)),
        ("paper_d", int(np.argmin(_pose_distance(pre[:, None], pre[None], sc.W, mode).sum(axis=1)))),
    ):
        slack = 2 * np.sqrt(h) * np.linalg.norm(P[m] - xbar)
        out[name] = (bool(C > slack), bool(L[m] < L.mean()), C / slack if slack > 0 else np.inf)
    return out


def main() -> int:
    vla = lambda S: [np.asarray(s, np.float64)[..., :7] for s in S]
    lib = lambda S: [_integrate_libero(np.clip(np.asarray(s, np.float64)[..., :7], -1, 1)) for s in S]
    rc = lambda S: [_integrate_libero(np.clip(np.asarray(s, np.float64)[..., sc.ARM_IDX], -1, 1)) for s in S]
    g = lambda p: sorted(f for f in glob.glob(str(ROOT / "data" / "cluster" / p)) if not f.endswith(".tmp.npz"))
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
    res = {"note": "S13, post hoc, descriptive: Proposition 3 sufficient condition C > 2 sqrt(h) ||x_m - xbar||_F"}
    for k, (files, load, h, mode, inc) in groups.items():
        rows = [decision(t, h, mode, inc) for f in files for t in load(np.load(f, allow_pickle=False)["aac_samples"])]
        res[k] = {"decisions": len(rows)}
        for name in ("squared", "paper_d"):
            a = np.array([r[name] for r in rows], float)
            res[k][name] = {
                "certified": round(float(a[:, 0].mean()), 4),
                "contracted": round(float(a[:, 1].mean()), 4),
                "median_gap_ratio": round(float(np.median(a[:, 2])), 3),
            }
        print(k, json.dumps(res[k]), flush=True)
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
