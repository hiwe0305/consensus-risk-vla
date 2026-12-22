#!/usr/bin/env python3
"""Held-out MBR risk of what each selector executes, at the D3 probe's restored C0 decisions (VLABench, pi0.5).

The medoid minimises the EMPIRICAL risk  R_N(x) = mean_k d(x, a_k)  over its own N samples (minimum Bayes risk
selection with loss d = the medoid's pose metric: position L2 + 0.05 m/rad x geodesic angle, mean over the first 8
steps). This script estimates the POPULATION risk  R(x) = E_{a ~ pi(.|o)} d(x, a)  without the self-scoring bias, on
samples that took no part in the selection:

  per decision (D3 probe: 20 stored + 20 fresh warm samples, cold0, 20 cold50 samples, all from the same restored state)
    pool      = stored[0:20] + warm[0:10]          (30 warm samples to select from)
    reference = warm[10:20]                        (10 held-out warm samples)
    R(x)      = mean_{r in reference} d(x, r)
    R_rel(x)  = R(x) / mean_{p in pool} R(p)       (1 = a typical warm sample; scale-free, so tasks can be pooled)

  selectors (what the closed-loop arms execute, plus the N-curve):
    sample0          pool[0]
    rejrand          ccs.select_rejrand on pool[0:20]
    medoid_N         medoid of pool[0:N], N in {2, 3, 5, 10, 20, 30}
    mean             ccs.mean_chunk of pool[0:20]  (NOT a policy sample: off the curve if the law is about samples)
    cold0            the noise-0 output;  cold50 = cold50[0];  cold50medoid = medoid of the 20 cold50 samples
    nearest_mean     the pool[0:20] sample closest to the mean chunk (a different centre estimate than the medoid)

Prints mean R_rel per selector for select_toy and the 9 other tasks (bootstrap CI over episodes), and writes
results/vlabench/cluster/medoid_risk.json.

  python analysis/medoid_risk.py [--probe data/cluster/vlabench/d3_probe]
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "flowbased_aac"))
from flowbased_aac.ccs import _pose_distance, mean_chunk, select_rejrand  # noqa: E402
from flowbased_aac.vlabench import common  # noqa: E402

H, W, MODE = 8, 0.05, "euler"
ALIAS_BACK = {v: k for d in common.TRACK_TASK_ALIASES.values() for k, v in d.items()}
NS = (2, 3, 5, 10, 20, 30)


def dist(x: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """d(x, y) for every y in Y; x (T, 7), Y (M, T, 7) -> (M,)"""
    return _pose_distance(np.asarray(Y, float)[:, :H], np.asarray(x, float)[None, :H], W, MODE)


def medoid(S: np.ndarray) -> int:
    pre = np.asarray(S, float)[:, :H]
    return int(np.argmin(_pose_distance(pre[:, None], pre[None], W, MODE).sum(axis=1)))


def decision_risks(warm, stored, cold0, cold50) -> dict:
    pool = np.concatenate([stored, warm[:10]])
    ref = warm[10:]
    R = lambda x: float(dist(x, ref).mean())
    base = float(np.mean([R(p) for p in pool]))
    out = {"sample0": R(pool[0]), "rejrand": R(pool[select_rejrand(pool[:20], H)["index"]])}
    for n in NS:
        out[f"medoid_{n}"] = R(pool[medoid(pool[:n])])
    m, _ = mean_chunk(pool[:20], H)
    out["mean"] = R(m)
    out["nearest_mean"] = R(pool[int(np.argmin(dist(m, pool[:20])))])
    out["cold0"] = R(cold0)
    out["cold50"] = R(cold50[0])
    out["cold50medoid"] = R(cold50[medoid(cold50)])
    return {k: v / base for k, v in out.items()}


def mprobe_risks(warm, stored, cold: dict) -> dict:
    """M1: held-out risk of the medoid of 20 samples (and of one sample) at each noise scale, with the SAME pool and
    reference construction as decision_risks (base = typical warm pool sample, reference = warm[10:20])."""
    pool = np.concatenate([stored, warm[:10]])
    ref = warm[10:]
    R = lambda x: float(dist(x, ref).mean())
    base = float(np.mean([R(p) for p in pool]))
    out = {}
    for name, S in cold.items():
        out[f"{name}medoid"] = R(S[medoid(S)]) / base
        out[name] = R(S[0]) / base
    return out


def run_mprobe(args) -> int:
    """M1 (results/experiments.json): R_rel per noise scale on the 9 non-toy tasks and select_toy, the law's predictions
    (coefficients frozen in the registration), and the validity checks."""
    reg = json.loads((ROOT / "results" / "experiments.json").read_text())
    m1 = next(e for e in reg["experiments"] if e["id"] == "M1")
    a, b = m1["law"]["intercept"], m1["law"]["slope"]
    groups: dict = {"select_toy": {}, "other9": {}}
    devs, n_dec = [], 0
    for f in sorted(glob.glob(str(Path(args.mprobe) / "*.npz"))):
        d3 = Path(args.probe) / Path(f).name
        if not d3.exists():
            continue
        z, w = np.load(f), np.load(d3)
        assert np.array_equal(z["decisions"], w["decisions"]), f
        task = ALIAS_BACK.get(str(z["task"]), str(z["task"]))
        g = "select_toy" if task == "select_toy" else "other9"
        ep = [mprobe_risks(w["warm"][j], w["stored_samples"][j], {k: z[k][j] for k in ("cold25", "cold50", "cold75")})
              for j in range(len(z["decisions"]))]
        devs += list(z["pos_dev"]); n_dec += len(ep)
        for k in ep[0]:
            groups[g].setdefault(k, []).append(float(np.mean([e[k] for e in ep])))
    rng = np.random.default_rng(0)
    res = {"decisions": n_dec, "median_pos_dev_m": float(np.median(devs)), "groups": {}, "law": {"intercept": a, "slope": b}}
    for g, d in groups.items():
        res["groups"][g] = {k: boot_ci(v, rng) for k, v in d.items()}
    o = res["groups"]["other9"]
    res["validity"] = {"replication_cold50medoid_R": o["cold50medoid"][0], "d3_value": m1["validity"]["d3_cold50medoid_R"],
                       "replication_ok": abs(o["cold50medoid"][0] - m1["validity"]["d3_cold50medoid_R"]) <= m1["validity"]["tol"],
                       "pos_dev_ok": res["median_pos_dev_m"] <= 0.002}
    res["predictions_other9"] = {arm: round(a + b * o[arm.replace("_h8", "")][0], 2)
                                 for arm in ("cold25medoid_h8", "cold75medoid_h8")}
    print(f"{n_dec} decisions, median pos_dev {res['median_pos_dev_m'] * 1000:.2f} mm")
    for g in groups:
        print(f"== {g}: " + ", ".join(f"{k} {v[0]:.3f} [{v[1]:.3f}; {v[2]:.3f}]" for k, v in sorted(res["groups"][g].items())))
    print("validity:", res["validity"])
    print("law predictions (9 tasks, success %):", res["predictions_other9"])
    Path(args.out).write_text(json.dumps(res, indent=1) + "\n")
    print(f"wrote {args.out}")
    return 0


def boot_ci(per_episode: list, rng, b: int = 2000) -> tuple:
    x = np.asarray(per_episode)
    bs = rng.choice(x, size=(b, len(x)), replace=True).mean(axis=1)
    return float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--probe", default=str(ROOT / "data" / "cluster" / "vlabench" / "d3_probe"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--mprobe", default=None, help="M1: the m_probe directory (cold25/50/75 samples at the D3 states)")
    args = ap.parse_args()
    if args.mprobe:
        args.out = args.out or str(ROOT / "results" / "vlabench" / "cluster" / "M1_predictions.json")
        return run_mprobe(args)
    args.out = args.out or str(ROOT / "results" / "vlabench" / "cluster" / "medoid_risk.json")
    groups: dict = {"select_toy": {}, "other9": {}}
    n_dec = 0
    for f in sorted(glob.glob(str(Path(args.probe) / "*.npz"))):
        z = np.load(f)
        task = ALIAS_BACK.get(str(z["task"]), str(z["task"]))
        g = "select_toy" if task == "select_toy" else "other9"
        ep = []
        for j in range(len(z["decisions"])):
            ep.append(decision_risks(z["warm"][j], z["stored_samples"][j], z["cold0"][j], z["cold50"][j]))
            n_dec += 1
        for k in ep[0]:
            groups[g].setdefault(k, []).append(float(np.mean([e[k] for e in ep])))
    rng = np.random.default_rng(0)
    res = {"decisions": n_dec, "definition": "mean over episodes of R_rel (held-out MBR risk / typical warm sample)", "groups": {}}
    for g, d in groups.items():
        res["groups"][g] = {k: boot_ci(v, rng) for k, v in d.items()}
        res["groups"][g]["episodes"] = len(next(iter(d.values())))
    order = ["sample0", "rejrand", "medoid_2", "medoid_3", "medoid_5", "medoid_10", "medoid_20", "medoid_30",
             "nearest_mean", "mean", "cold0", "cold50", "cold50medoid"]
    print(f"{n_dec} decisions; R_rel = held-out MBR risk relative to a typical warm sample (lower = more central)")
    for g in groups:
        print(f"== {g} ({res['groups'][g]['episodes']} episodes)")
        for k in order:
            m, lo, hi = res["groups"][g][k]
            print(f"   {k:13s} {m:.3f} [{lo:.3f}; {hi:.3f}]")
    Path(args.out).write_text(json.dumps(res, indent=1) + "\n")
    print(f"wrote {Path(args.out).relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
