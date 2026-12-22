#!/usr/bin/env python3
"""H1-1 (docs/PLAN_2026-12-06.md; descriptive, post hoc): does the medoid execute shorter motions than a typical sample?

  1. path ratio = mean path length of the executed sample / mean path length of all N samples, per task, from the banks
     (aac_samples + the executed index): RoboCasa medoid_h50 (h = 50, libero_delta, arm dims clipped to [-1, 1] as in
     eval_robocasa.select_index) and VLABench sample0 / medoid / cold25medoid / cold50medoid / cold75medoid (h = 8,
     absolute targets; the jump from the current pose is not counted). sample0 is the control (ratio 1 by construction
     of the expectation).
  2. RoboCasa executed path per decision, medoid_h50 vs fixed_50 (fixed banks keep the executed chunk).
  3. RoboCasa time to success (end_step of successful episodes) and the share of failures that hit max_steps.
Episode-level bootstrap CIs. Writes results/robocasa/cluster/H1_motion.json.
"""

from __future__ import annotations

import csv
import glob
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "flowbased_aac"))
from flowbased_aac.ccs import path_length  # noqa: E402

ARM_IDX = np.r_[0:3, 3:6, 6]  # robocasa model action -> [eef dpos, eef drot, gripper] (eval_robocasa.ARM_IDX)
RC_SELECT_ARMS = ("medoid_h50", "ampmedoid_h50", "medoid_h25", "ampmedoid_h25")
VLA_ARMS = ("sample0_h8", "medoid_h8", "cold25medoid_h8", "cold50medoid_h8", "cold75medoid_h8")


def path_ratio(samples: np.ndarray, picks: np.ndarray, h: int, action_space: str = "absolute") -> float:
    """samples (D, N, T, >= 7), picks (D,) -> sum_d path[d, pick_d] / sum_d mean_n path[d, n]."""
    pl = np.stack([path_length(s, h, action_space) for s in samples])  # (D, N)
    return float(pl[np.arange(len(picks)), np.asarray(picks, int)].sum() / pl.mean(axis=1).sum())


def rc_samples(z) -> np.ndarray:
    return np.clip(np.asarray(z["aac_samples"], np.float64)[..., ARM_IDX], -1.0, 1.0)


def boot(x, rng, b=2000) -> list:
    x = np.asarray(x, float)
    bs = rng.choice(x, size=(b, len(x)), replace=True).mean(axis=1)
    return [
        round(float(x.mean()), 4),
        round(float(np.percentile(bs, 2.5)), 4),
        round(float(np.percentile(bs, 97.5)), 4),
    ]


def main() -> int:
    rng = np.random.default_rng(0)
    res: dict = {
        "note": "descriptive, post hoc (H1-1)",
        "path_ratio": {},
        "robocasa_executed_path_m": {},
        "robocasa_time": {},
    }
    # 1a. RoboCasa selector arms (H1-6 adds ampmedoid_h50 and the h = 25 arms of H2 / H2b)
    for arm in RC_SELECT_ARMS:
        h = int(arm.rsplit("_h", 1)[1])
        by_task: dict = {}
        for f in sorted(glob.glob(str(ROOT / f"data/cluster/robocasa/{arm}/*/state_bank/*.npz"))):
            z = np.load(f)
            by_task.setdefault(f.split("/")[-3], []).append(
                path_ratio(rc_samples(z), z["select_index"], h, "libero_delta")
            )
        if by_task:
            res["path_ratio"][f"robocasa:{arm}"] = {t: boot(v, rng) for t, v in by_task.items()}
            res["path_ratio"][f"robocasa:{arm}"]["all"] = boot(sum(by_task.values(), []), rng)
        if arm == "medoid_h50":
            per_task = by_task
    # 1b. VLABench arms
    for arm in VLA_ARMS:
        eps, toy = [], []
        for f in sorted(glob.glob(str(ROOT / f"data/cluster/vlabench/T*/{arm}/*/state_bank/*.npz"))):
            if f.endswith(".tmp.npz"):
                continue
            z = np.load(f)
            r = path_ratio(z["aac_samples"], z["picks"], 8)
            (toy if "/select_toy/" in f else eps).append(r)
        res["path_ratio"][f"vlabench:{arm}"] = {"other9": boot(eps, rng), "select_toy": boot(toy, rng)}
    # 2. executed path per decision, RoboCasa
    for arm in ("fixed_50", "medoid_h50", "ampmedoid_h50"):
        out = {}
        for t in sorted(per_task):
            v = []
            for f in sorted(glob.glob(str(ROOT / f"data/cluster/robocasa/{arm}/{t}/state_bank/*.npz"))):
                c = np.clip(np.load(f)["chunks"][..., ARM_IDX].astype(np.float64), -1.0, 1.0)
                v.append(float(path_length(c, 50, "libero_delta").mean()))
            out[t] = boot(v, rng)
        res["robocasa_executed_path_m"][arm] = out
    # 3. time to success and time-outs
    for arm in ("fixed_50", "medoid_h50", "ampmedoid_h50", "fixed_25", "medoid_h25", "ampmedoid_h25"):
        rows = [
            r
            for f in glob.glob(str(ROOT / f"results/robocasa/cluster/{arm}/*/episodes.csv"))
            for r in csv.DictReader(open(f))
        ]
        succ = [int(r["end_step"]) for r in rows if r["success"] == "1"]
        fail = [r for r in rows if r["success"] != "1"]
        res["robocasa_time"][arm] = {
            "episodes": len(rows),
            "successes": len(succ),
            "success_end_step_median": float(np.median(succ)),
            "success_end_step_mean": boot(succ, rng),
            "failures_at_max_steps": f"{sum(r['end_step'] == r['max_steps'] for r in fail)}/{len(fail)}",
        }
    out = ROOT / "results/robocasa/cluster/H1_motion.json"
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
