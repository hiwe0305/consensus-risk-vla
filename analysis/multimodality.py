#!/usr/bin/env python3
"""D1: multimodality of the N sampled chunks per decision (docs/RESEARCH_PROGRAM.md 3.5; rule pre-registered in
results/experiments.json, experiment L2, field d1_rule). This file's sha1 is recorded there: do not change the
definitions below after registration; add new statistics under new names instead.

Per decision (N samples, first h = 8 steps; the medoid's pose metric of flowbased_aac/ccs.py: position L2 + 0.05 m/rad x
geodesic angle, mean over steps; LIBERO deltas integrated to a trajectory first):
  1. 2-medoids (exhaustive over all pairs) -> medoids a, b; every sample joins the nearer one.
  2. R = d(a, b) / mean distance of the non-medoid samples to their own medoid (separation ratio).
     m = size of the smaller cluster / N (minority fraction).
  3. Null: B = 32 Gaussian sets with the samples' own mean and covariance (drawn in the span of the centred samples,
     so the rank matches), same metric and clustering -> R_null. q = 95th percentile of R_null.
  4. The decision is MULTIMODAL iff R > q and m >= 0.2 (at least 4 of 20 samples on the other side: two real modes, not
     a few outliers, which is the tail-trimming case).
Task D1 = mean over episodes of the fraction of multimodal decisions (decisions subsampled evenly to at most
--max-per-episode per episode; the selection does not depend on outcomes).

  python analysis/multimodality.py --bank-root data/cluster/vlabench/T1/medoid_h8 --space absolute --out d1.json
  python analysis/multimodality.py --selftest
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "flowbased_aac"))
from flowbased_aac.ccs import VARIANTS, _integrate_libero, _pose_distance  # noqa: E402

H, B, Q, MIN_FRAC, SEED = 8, 32, 0.95, 0.2, 0
ROT_MODE = {"absolute": "euler", "libero_delta": "rotvec"}


def pairwise_reference(x: np.ndarray, space: str) -> np.ndarray:
    """x: (n, h, 7) in metric coordinates (absolute poses or integrated LIBERO trajectories). The definition."""
    return _pose_distance(x[:, None], x[None, :], VARIANTS["medoid"].rot_weight, ROT_MODE[space])


def pairwise(x: np.ndarray, space: str) -> np.ndarray:
    """Same metric as pairwise_reference (checked in the selftest), via unit quaternions: angle = 2 acos |<q_i, q_j>|."""
    from scipy.spatial.transform import Rotation
    n, h, _ = x.shape
    rot = (Rotation.from_euler("xyz", x[..., 3:6].reshape(-1, 3)) if space == "absolute"
           else Rotation.from_rotvec(x[..., 3:6].reshape(-1, 3)))
    q = rot.as_quat().reshape(n, h, 4)
    dot = np.abs(np.einsum("itk,jtk->ijt", q, q))
    ang = 2 * np.arccos(np.clip(dot, 0.0, 1.0))
    pos = np.linalg.norm(x[:, None, :, :3] - x[None, :, :, :3], axis=-1)
    return (pos + VARIANTS["medoid"].rot_weight * ang).mean(axis=-1)


def two_medoids(d: np.ndarray):
    n = len(d); i, j = np.triu_indices(n, 1)
    cost = np.minimum(d[:, i], d[:, j]).sum(axis=0)
    k = int(np.argmin(cost)); a, b = int(i[k]), int(j[k])
    to_a = d[:, a] <= d[:, b]
    return a, b, to_a


def separation(d: np.ndarray):
    a, b, to_a = two_medoids(d)
    n = len(d); own = np.where(to_a, d[:, a], d[:, b])
    rest = np.ones(n, bool); rest[[a, b]] = False
    within = float(own[rest].mean()) if rest.any() else 0.0
    r = float(d[a, b] / (within + 1e-9))
    m = float(min(to_a.sum(), n - to_a.sum()) / n)
    return r, m


def to_metric(samples: np.ndarray, space: str, h: int = H) -> np.ndarray:
    s = np.asarray(samples, dtype=np.float64)[:, :, :7]
    if space == "libero_delta":
        s = _integrate_libero(s)
    else:  # unwrap euler angles around the first sample's first step (same rotations, so the metric is unchanged;
        s = s.copy()  # only the Gaussian null needs coordinates without a 2 pi jump, e.g. roll near +-pi)
        ref = s[0, 0, 3:6]
        s[..., 3:6] = ref + (s[..., 3:6] - ref + np.pi) % (2 * np.pi) - np.pi
    return s[:, :h]


def decision_stats(samples: np.ndarray, space: str, rng: np.random.Generator, h: int = H, b: int = B) -> dict:
    x = to_metric(samples, space, h); n = len(x)
    r, m = separation(pairwise(x, space))
    flat = x.reshape(n, -1); mu = flat.mean(0); xc = flat - mu
    null = []
    for _ in range(b):
        g = rng.standard_normal((n, n)) / np.sqrt(n - 1)
        z = (mu + g @ xc).reshape(x.shape)                 # Gaussian with the samples' mean and covariance
        null.append(separation(pairwise(z, space))[0])
    q = float(np.quantile(null, Q))
    return {"R": round(r, 4), "m": round(m, 3), "q": round(q, 4), "multimodal": bool(r > q and m >= MIN_FRAC)}


def bank_files(root: str):
    return sorted(glob.glob(os.path.join(root, "**", "state_bank", "*.npz"), recursive=True))


def task_of(path: str) -> str:
    stem = Path(path).stem                                   # VLABench: <task>_epNN ; LIBERO: see eval_libero naming
    m = re.match(r"(.+)_ep\d+$", stem) or re.match(r"(task\d+)_trial\d+$", stem)
    return m.group(1) if m else stem


def run(paths, space: str, max_per_episode: int, task_key=task_of) -> dict:
    rng = np.random.default_rng(SEED)
    per_task: dict = {}
    for p in paths:
        z = np.load(p, allow_pickle=False)
        if "aac_samples" not in z.files:
            continue
        smp = z["aac_samples"]
        idx = np.unique(np.linspace(0, len(smp) - 1, min(len(smp), max_per_episode)).round().astype(int))
        flags = [decision_stats(smp[i], space, rng)["multimodal"] for i in idx]
        per_task.setdefault(task_key(p), []).append(float(np.mean(flags)) if flags else 0.0)
    return {t: {"D1": round(float(np.mean(v)), 4), "episodes": len(v)} for t, v in sorted(per_task.items())}


def selftest() -> None:
    rng = np.random.default_rng(1)
    base = np.zeros((10, 7)); base[:, 0] = np.linspace(0, 0.1, 10); base[:, 3] = np.pi
    def batch(kind):
        x = np.repeat(base[None], 20, 0) + rng.normal(0, 0.004, (20, 10, 7)) * np.r_[1, 1, 1, 0.1, 0.1, 0.1, 0]
        if kind == "bimodal":
            x[:10, :, 1] += 0.06; x[10:, :, 1] -= 0.06
        if kind == "outliers":
            x[:2, :, 1] += 0.15                              # 2 of 20 far away: tails, not a second mode
        return x
    rates = {k: np.mean([decision_stats(batch(k), "absolute", rng)["multimodal"] for _ in range(40)])
             for k in ("unimodal", "bimodal", "outliers")}
    assert rates["unimodal"] <= 0.15, rates
    assert rates["bimodal"] >= 0.9, rates
    assert rates["outliers"] <= 0.15, rates
    lib = np.zeros((20, 10, 7)); lib[:, :, 0] = 0.5; lib += rng.normal(0, 0.02, lib.shape) * np.r_[1, 1, 1, 1, 1, 1, 0]
    lib2 = lib.copy(); lib2[:10, :, 1] += 0.5; lib2[10:, :, 1] -= 0.5
    assert not decision_stats(lib, "libero_delta", rng)["multimodal"]
    wrap = batch("unimodal"); wrap[:, :, 3] = np.pi + rng.normal(0, 0.01, (20, 10)); wrap[..., 3] -= 2 * np.pi * (wrap[..., 3] > np.pi)
    assert (wrap[..., 3] < 0).any() and (wrap[..., 3] > 0).any()          # straddles +-pi
    assert np.mean([decision_stats(wrap, "absolute", rng)["multimodal"] for _ in range(10)]) <= 0.2
    for sp, xx in (("absolute", batch("bimodal")), ("libero_delta", to_metric(lib2, "libero_delta"))):
        assert np.allclose(pairwise(xx[:, :H], sp), pairwise_reference(xx[:, :H], sp), atol=1e-7), sp
    assert decision_stats(lib2, "libero_delta", rng)["multimodal"]
    print(f"[PASS] D1: false-positive rate unimodal {rates['unimodal']:.2f}, outliers {rates['outliers']:.2f}; "
          f"bimodal detected {rates['bimodal']:.2f}; LIBERO deltas")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bank-root", nargs="*", default=[])
    ap.add_argument("--space", choices=list(ROT_MODE), default="absolute")
    ap.add_argument("--max-per-episode", type=int, default=20)
    ap.add_argument("--out")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest(); return 0
    paths = [p for r in args.bank_root for p in bank_files(r)]
    res = {"space": args.space, "files": len(paths), "params": {"h": H, "B": B, "q": Q, "min_frac": MIN_FRAC, "seed": SEED,
           "max_per_episode": args.max_per_episode}, "tasks": run(paths, args.space, args.max_per_episode)}
    text = json.dumps(res, indent=1)
    if args.out:
        Path(args.out).write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
