#!/usr/bin/env python3
"""S5 (post hoc data; decision rule below fixed in results/experiments.json before this script was first run, 09/12/2026):
can the slope of the risk law of a policy--environment pair be estimated from the banks of ONE arm that executes a
single sample, without running selection arms?

Idea. In a sample0 arm the executed chunk is one random draw among the policy's samples, so within a task how
off-centre it is (R_rel of the executed sample) varies by chance from episode to episode. Regressing episode success on
the episode's mean R_rel, with task fixed effects, estimates d success / d R_rel -- the law's slope -- inside one arm.

Construction (same as R1 / L3 / L4, imported, not modified): pool = samples[0:10] (sample 0 = executed), reference =
samples[10:20], R_rel = R(sample 0) / mean R(pool), lambda = 0.05, h = 8; VLABench euler on raw poses, LIBERO
libero_delta integration + rotvec. Measurement noise in R_rel attenuates a regression slope, so the slope is divided by
the split-half reliability of the episode mean (reference halves 10:15 / 15:20, task-demeaned, Spearman-Brown).

Pairs (one-sample arm with stored samples): VLABench pi0.5 (9 tasks, select_toy excluded), LIBERO-10 pi0.5 and pi0,
LIBERO-PRO object+env pi0.5, pi0, GR00T N1.7. RoboCasa is excluded: its one-sample arm (fixed_50) stores no samples.

Decision rule (registered):
  Primary   b = 100 * within-task slope of success on the episode mean R_rel over ALL decisions, / reliability.
  Secondary the same over the first 10 decisions (shorter window: expected attenuated by about 10 / T).
  P1  ordering:    VLABench pi0.5 has the most negative primary b of the six pairs.
  P2  calibration: the cross-arm implied slope (Table tab:slopes) lies inside the 95% CI of b for >= 5 of 6 pairs.
  The predictor is USEFUL if P1 and P2 hold; UNINFORMATIVE if every CI contains 0 and spans more than 40 points;
  otherwise it FAILS. Pearson r across the pairs is descriptive.

  python analysis/slope_predictor.py  ->  results/slope_predictor.json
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
H = 8
OUT = ROOT / "results" / "slope_predictor.json"
DATA = ROOT / "data" / "cluster"
# cross-arm implied slope [CI] per pair, gain of the medoid over one sample / dR (paper Table tab:slopes)
CROSS = {
    "vlabench_pi05": (-47, -56, -38),
    "libero_pi05": (-12, -24, 0),
    "libero_pi0": (-17, -34, 2),
    "liberopro_pi05": (2.5, -8, 14),
    "liberopro_pi0": (-11, -23, -0.5),
    "liberopro_groot": (-1, -13, 11),
}


def within_task_slope(x, y, task) -> float:
    """OLS slope of y on x after removing task means from both (task fixed effects)."""
    x, y, task = np.asarray(x, float), np.asarray(y, float), np.asarray(task)
    xd, yd = x.copy(), y.copy()
    for t in np.unique(task):
        m = task == t
        xd[m] -= x[m].mean()
        yd[m] -= y[m].mean()
    sxx = float(xd @ xd)
    if sxx <= 1e-12:
        raise ValueError("x has no within-task variance")
    return float(xd @ yd) / sxx


def spearman_brown(r_half: float) -> float:
    return 2 * r_half / (1 + r_half)


def rel_risks(traj: np.ndarray, h: int, mode: str) -> dict:
    """traj (20, T, 7) -> R_rel of sample 0 against the full reference (10:20) and its two halves."""
    pre = traj[:, :h]
    pool = pre[:10]
    out = {}
    for name, ref in (("full", pre[10:20]), ("half_a", pre[10:15]), ("half_b", pre[15:20])):
        R = _pose_distance(ref[:, None], pool[None], W, mode).mean(axis=0)  # (10,) risk of each pool sample
        out[name] = float(R[0] / R.mean())
    return out


def _vlabench(arm: str = "sample0_h8"):
    for f in sorted(glob.glob(str(DATA / "vlabench" / "T*" / arm / "*" / "state_bank" / "*.npz"))):
        if f.endswith(".tmp.npz") or "/select_toy/" in f:
            continue
        z = np.load(f, allow_pickle=False)
        task = f.split("/")[-3]
        yield task, bool(z["success"]), [np.asarray(s, np.float64)[..., :7] for s in z["aac_samples"]], "euler"


def _libero(run: str, suites, arm: str = "sample0_h8"):
    for su in suites:
        for f in sorted(glob.glob(str(DATA / run / su / arm / "state_bank" / "*.npz"))):
            if f.endswith(".tmp.npz"):
                continue
            z = np.load(f, allow_pickle=False)
            task = su + ":" + Path(f).stem.split("_trial")[0]
            yield (
                task,
                bool(z["success"]),
                [_integrate_libero(np.clip(np.asarray(s, np.float64)[..., :7], -1, 1)) for s in z["aac_samples"]],
                "rotvec",
            )


PAIRS = {
    "vlabench_pi05": lambda: _vlabench(),
    "libero_pi05": lambda: _libero("libero", ["libero_10"]),
    "libero_pi0": lambda: _libero("libero_pi0", ["libero_10"]),
    "liberopro_pi05": lambda: _libero("libero", ["libero_10_object", "libero_10_env"]),
    "liberopro_pi0": lambda: _libero("libero_pi0", ["libero_10_object", "libero_10_env"]),
    "liberopro_groot": lambda: _libero("libero_groot", ["libero_10_object", "libero_10_env"]),
}


def episodes(pair: str) -> dict:
    rows = {"task": [], "y": [], "all": [], "first10": [], "half_a": [], "half_b": [], "T": []}
    for task, ok, decisions, mode in PAIRS[pair]():
        r = [rel_risks(t, H, mode) for t in decisions]
        rows["task"].append(task)
        rows["y"].append(float(ok))
        rows["T"].append(len(r))
        rows["all"].append(np.mean([d["full"] for d in r]))
        rows["first10"].append(np.mean([d["full"] for d in r[:10]]))
        rows["half_a"].append(np.mean([d["half_a"] for d in r]))
        rows["half_b"].append(np.mean([d["half_b"] for d in r]))
    return {k: np.asarray(v) for k, v in rows.items()}


def _demean(x, task):
    x = np.asarray(x, float).copy()
    for t in np.unique(task):
        x[task == t] -= x[task == t].mean()
    return x


def estimate(e: dict, rng, b: int = 2000) -> dict:
    task = e["task"]
    rel = spearman_brown(float(np.corrcoef(_demean(e["half_a"], task), _demean(e["half_b"], task))[0, 1]))
    idx_by_task = [np.flatnonzero(task == t) for t in np.unique(task)]
    out = {
        "episodes": int(len(task)),
        "success": round(100 * e["y"].mean(), 1),
        "mean_decisions": round(float(e["T"].mean()), 1),
        "reliability": round(rel, 3),
        "sd_within_x": round(float(_demean(e["all"], task).std()), 4),
    }
    for win in ("all", "first10"):
        raw = 100 * within_task_slope(e[win], e["y"], task)
        bs = []
        for _ in range(b):
            ii = np.concatenate([rng.choice(ix, ix.size) for ix in idx_by_task])
            bs.append(100 * within_task_slope(e[win][ii], e["y"][ii], task[ii]))
        lo, hi = np.percentile(bs, [2.5, 97.5])
        out[win] = {
            "raw": round(raw, 1),
            "raw_ci": [round(lo, 1), round(hi, 1)],
            "corrected": round(raw / rel, 1),
            "corrected_ci": [round(lo / rel, 1), round(hi / rel, 1)],
        }
    return out


def grade(res: dict) -> dict:
    prim = {p: res[p]["all"] for p in CROSS}
    p1 = min(prim, key=lambda p: prim[p]["corrected"]) == "vlabench_pi05"
    inside = {p: bool(prim[p]["corrected_ci"][0] <= CROSS[p][0] <= prim[p]["corrected_ci"][1]) for p in CROSS}
    p2 = sum(inside.values()) >= 5
    unin = all(
        c["corrected_ci"][0] <= 0 <= c["corrected_ci"][1] and c["corrected_ci"][1] - c["corrected_ci"][0] > 40
        for c in prim.values()
    )
    r = float(np.corrcoef([prim[p]["corrected"] for p in CROSS], [CROSS[p][0] for p in CROSS])[0, 1])
    return {
        "P1_vlabench_steepest": p1,
        "P2_inside": inside,
        "P2": p2,
        "pearson_r": round(r, 3),
        "verdict": "USEFUL" if p1 and p2 else "UNINFORMATIVE" if unin else "FAILS",
    }


def main() -> int:
    rng = np.random.default_rng(0)
    res = {"note": "S5, post hoc data, registered rule; slopes in success points per unit R_rel", "cross_arm": CROSS}
    for p in PAIRS:
        res[p] = estimate(episodes(p), rng)
        print(p, json.dumps(res[p]), flush=True)
    res["grade"] = grade(res)
    print("grade", json.dumps(res["grade"]))
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
