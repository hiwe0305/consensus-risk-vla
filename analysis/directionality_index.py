#!/usr/bin/env python3
"""S14 (post hoc, registered 18/12/2026 before running): directionality index and medoid path contraction.

Proposition 3 of the AuRo article (isotropic spread) predicts that the risk-minimizing chunk barely moves when the drift
of the mean trajectory is small relative to the spread. Per decision of the stored 20-sample banks we measure
  rho        = sum_t |mu_t - o| / ((1/N) sum_i sum_t |p_t(a_i) - o|)  in [0, 1]   (mu_t: sample mean; o: origin)
  path ratio = L(x_m) / mean_i L(a_i), x_m the medoid under the article's d (Eq. 1)
with o = 0 for the delta benchmarks and o = mu_1 for VLABench (absolute targets, no stored start).
Predictions (registry S14): P1 median rho lower in both RoboCasa365 groups than in VLABench and LIBERO-10;
P2 Spearman(rho, path ratio) > 0 within every group (95% bootstrap CI over bank files above 0).
Groups, banks, metric spaces and prefixes copied from S13 (analysis/shrinkage_condition.py, not modified).

  python analysis/directionality_index.py  ->  results/directionality_index.json
"""

from __future__ import annotations

import glob
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "flowbased_aac"))
import shrinkage_check as sc  # noqa: E402
from flowbased_aac.ccs import _integrate_libero, _pose_distance  # noqa: E402

OUT = ROOT / "results" / "directionality_index.json"
BOOT, SEED = 1000, 0


def directionality(P: np.ndarray, origin: np.ndarray) -> float:
    """P (N, h, 3) positions; drift of the sample-mean trajectory relative to the samples' mean excursion."""
    P = np.asarray(P, float) - np.asarray(origin, float)
    spread = np.linalg.norm(P, axis=-1).sum(axis=1).mean()
    return float(np.linalg.norm(P.mean(axis=0), axis=-1).sum() / spread) if spread > 0 else 1.0


def path_ratio(P: np.ndarray, m: int, include_start: bool) -> float:
    """Path length of sample m over the mean path length of all samples."""
    L = sc.path(P, include_start)
    return float(L[m] / L.mean())


def _decision(traj: np.ndarray, h: int, mode: str, include_start: bool) -> tuple[float, float]:
    pre = traj[:, :h]
    P = pre[..., :3]
    origin = np.zeros(3) if include_start else P[:, 0].mean(axis=0)
    m = int(np.argmin(_pose_distance(pre[:, None], pre[None], sc.W, mode).sum(axis=1)))
    return directionality(P, origin), path_ratio(P, m, include_start)


def _spearman_ci(per_file: list[np.ndarray]) -> tuple[float, list[float]]:
    allr = np.concatenate(per_file)
    rho = float(spearmanr(allr[:, 0], allr[:, 1]).statistic)
    rng = np.random.default_rng(SEED)
    boot = []
    for _ in range(BOOT):
        pick = np.concatenate([per_file[i] for i in rng.integers(0, len(per_file), len(per_file))])
        boot.append(spearmanr(pick[:, 0], pick[:, 1]).statistic)
    return rho, [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))]


def _fingerprint(files: list[str]) -> str:
    """Script source plus bank names and sizes: a stored group is reused only if neither changed."""
    import hashlib
    h = hashlib.sha1(Path(__file__).read_bytes())
    for f in sorted(files):
        h.update(f"{f}:{Path(f).stat().st_size}".encode())
    return h.hexdigest()[:16]


def main() -> int:
    vla = lambda S: [np.asarray(s, np.float64)[..., :7] for s in S]
    lib = lambda S: [_integrate_libero(np.clip(np.asarray(s, np.float64)[..., :7], -1, 1)) for s in S]
    rc = lambda S: [_integrate_libero(np.clip(np.asarray(s, np.float64)[..., sc.ARM_IDX], -1, 1)) for s in S]
    g = lambda p: sorted(f for f in glob.glob(str(ROOT / "data" / "cluster" / p)) if not f.endswith(".tmp.npz"))
    groups = {  # copied from analysis/shrinkage_condition.py (S13)
        "vlabench_pi05_h8": ([f for f in g("vlabench/T*/medoid_h8/*/state_bank/*.npz") if "/select_toy/" not in f],
                             vla, 8, "euler", False),
        "libero_pi05_h8": (g("libero/libero_10/sample0_h8/state_bank/*.npz"), lib, 8, "rotvec", True),
        "robocasa_pi05_h25": (g("robocasa/medoid_h25/*/state_bank/*.npz"), rc, 25, "rotvec", True),
        "robocasa_pi05_h50": (g("robocasa/medoid_h50/*/state_bank/*.npz"), rc, 50, "rotvec", True),
    }
    note = "S14, post hoc (registered before running): directionality index rho and medoid path ratio"
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    if res.get("note") != note:
        res = {"note": note}
    for k, (files, load, h, mode, inc) in groups.items():
        fp = _fingerprint(files)
        if k in res and res[k].get("fingerprint") == fp:  # resume: same code and banks as the interrupted run
            print(k, "kept from", OUT.name, flush=True)
            continue
        per_file = [np.array([_decision(t, h, mode, inc) for t in load(np.load(f, allow_pickle=False)["aac_samples"])])
                    for f in files]
        per_file = [a for a in per_file if len(a)]
        allr = np.concatenate(per_file)
        rho, ci = _spearman_ci(per_file)
        res[k] = {"decisions": int(len(allr)), "bank_files": len(per_file),
                  "median_rho": round(float(np.median(allr[:, 0])), 3),
                  "contracted_share": round(float((allr[:, 1] < 1).mean()), 4),
                  "spearman": round(rho, 3), "spearman_ci95": [round(x, 3) for x in ci], "fingerprint": fp}
        print(k, json.dumps(res[k]), flush=True)
        OUT.write_text(json.dumps(res, indent=1) + "\n")  # after every group, so an interruption loses at most one
    return 0


if __name__ == "__main__":
    sys.exit(main())
