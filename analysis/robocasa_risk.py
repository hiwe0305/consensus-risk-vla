#!/usr/bin/env python3
"""R1 (post hoc, after B1): does the medoid lower the held-out MBR risk on RoboCasa365 as much as on VLABench?

B1 found medoid_h50 - fixed_50 = -0.8 [-7.2; +6.4] points on RoboCasa365 (prediction +2..+12 failed). On VLABench the
success of every policy-sample selector follows success ~ 68.3 - 42.4 R_rel (docs/MEDOID_THEORY.md, section 3; passed the
prospective test M1). This script measures R_rel on both benchmarks with ONE construction, from the 20 samples each bank
stores per decision (no fresh samples exist for RoboCasa):

  pool      = samples[0:10]      (selection)          reference = samples[10:20]   (held out)
  R(x)      = mean_{r in reference} d(x, r)           R_rel(x) = R(x) / mean_{p in pool} R(p)
  selectors : sample0 = pool[0];  medoid_N = medoid of pool[0:N], N in {2, 3, 5, 10}

  d (VLABench)  ccs metric of the medoid_h8 arm: absolute pose, position L2 + 0.05 m/rad x euler-geodesic angle, mean
                over the first 8 steps
  d (RoboCasa)  ccs metric of the medoid_h50 arm: arm dims (eef dpos, drot, gripper) clipped to [-1, 1], integrated into
                a trajectory (libero_delta), position L2 + 0.05 m/rad x geodesic angle, mean over steps. Two horizons:
                h = 50 (what the medoid_h50 arm minimised) and h = 8 (the VLABench horizon).

Banks: VLABench = C0 vclu:medoid_h8 (9 non-toy tasks, data/cluster/vlabench/T*/medoid_h8), RoboCasa = B1
rcclu:medoid_h50 (data/cluster/robocasa/medoid_h50). Episode-level bootstrap CIs.

DECISION RULE (written before this script was first run, 06/12/2026):
  dR_X  = R_rel(sample0) - R_rel(medoid_10) on benchmark X;   kappa = dR_RoboCasa / dR_VLABench
  If the VLABench law transferred with its slope, the B1 gain would be about +12.3 x kappa points (12.3 = C4's
  medoid - sample0 on VLABench, 20 samples; kappa uses N = 10 on both sides, so the scale cancels to first order).
  (a) 12.3 x kappa > +6.4 (the B1 CI's upper end)        -> the medoid IS more central on RoboCasa but success does not
      follow: the slope is environment-specific, and the law does not transfer as is.
  (b) 12.3 x kappa inside [-7.2; +6.4]                     -> consistent with the law: the medoid barely changes the risk
      on RoboCasa, which explains B1 without a new slope.
  Reported for h = 50 (primary: what the arm optimised) and h = 8 (secondary).

  python analysis/robocasa_risk.py   ->  results/robocasa/cluster/R1_risk.json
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
from flowbased_aac.ccs import _integrate_libero, _pose_distance  # noqa: E402

W = 0.05
NS = (2, 3, 5, 10)
ARM_IDX = np.r_[0:3, 3:6, 6]  # robocasa model action -> [eef dpos, eef drot, gripper] (eval_robocasa.ARM_IDX)
C4_GAIN = 12.3
B1_CI = (-7.2, 6.4)


def medoid(pre: np.ndarray, mode: str) -> int:
    return int(np.argmin(_pose_distance(pre[:, None], pre[None], W, mode).sum(axis=1)))


def risks(traj: np.ndarray, h: int, mode: str) -> dict:
    """traj (20, T, 7) trajectories in the metric's space -> R_rel per selector for one decision."""
    pre = traj[:, :h]
    pool, ref = pre[:10], pre[10:20]
    R = lambda x: float(_pose_distance(ref, x[None], W, mode).mean())
    base = float(np.mean([R(p) for p in pool]))
    out = {"sample0": R(pool[0])}
    for n in NS:
        out[f"medoid_{n}"] = R(pool[medoid(pool[:n], mode)])
    out = {k: v / base for k, v in out.items()}
    out["base_m"] = base
    return out


def vlabench_banks(root: Path):
    for f in sorted(glob.glob(str(root / "T*" / "medoid_h8" / "*" / "state_bank" / "*.npz"))):
        if f.endswith(".tmp.npz") or "/select_toy/" in f:
            continue
        z = np.load(f)
        yield f, [np.asarray(s, np.float64)[..., :7] for s in z["aac_samples"]]


def robocasa_banks(root: Path):
    for f in sorted(glob.glob(str(root / "medoid_h50" / "*" / "state_bank" / "*.npz"))):
        if f.endswith(".tmp.npz"):
            continue
        z = np.load(f)
        yield f, [_integrate_libero(np.clip(np.asarray(s, np.float64)[..., ARM_IDX], -1.0, 1.0)) for s in z["aac_samples"]]


def collect(banks, specs: dict) -> dict:
    """specs: name -> (h, rot_mode). Returns name -> {selector: [per-episode mean R_rel]}."""
    res = {k: {} for k in specs}
    for _, decisions in banks:
        for name, (h, mode) in specs.items():
            ep = [risks(t, h, mode) for t in decisions]
            for k in ep[0]:
                res[name].setdefault(k, []).append(float(np.mean([e[k] for e in ep])))
    return res


def boot(x, rng, b=2000):
    x = np.asarray(x)
    bs = rng.choice(x, size=(b, len(x)), replace=True).mean(axis=1)
    return [float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vlabench", default=str(ROOT / "data" / "cluster" / "vlabench"))
    ap.add_argument("--robocasa", default=str(ROOT / "data" / "cluster" / "robocasa"))
    ap.add_argument("--out", default=str(ROOT / "results" / "robocasa" / "cluster" / "R1_risk.json"))
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    groups = {
        "vlabench_h8": collect(vlabench_banks(Path(args.vlabench)), {"h8": (8, "euler")})["h8"],
        **{f"robocasa_{k}": v for k, v in
           collect(robocasa_banks(Path(args.robocasa)), {"h50": (50, "rotvec"), "h8": (8, "rotvec")}).items()},
    }
    res = {"construction": "pool = samples[0:10], reference = samples[10:20]; R_rel = R / mean R(pool)", "groups": {}}
    for g, d in groups.items():
        res["groups"][g] = {k: boot(v, rng) for k, v in d.items()}
        res["groups"][g]["episodes"] = len(d["sample0"])
        # paired difference sample0 - medoid_10, per episode
        res["groups"][g]["dR_sample0_minus_medoid10"] = boot(np.subtract(d["sample0"], d["medoid_10"]), rng)
    dv = res["groups"]["vlabench_h8"]["dR_sample0_minus_medoid10"][0]
    res["rule"] = {}
    for g in ("robocasa_h50", "robocasa_h8"):
        kappa = res["groups"][g]["dR_sample0_minus_medoid10"][0] / dv
        pred = C4_GAIN * kappa
        res["rule"][g] = {"kappa": round(kappa, 3), "predicted_B1_gain": round(pred, 2),
                          "verdict": "(a) slope does not transfer" if pred > B1_CI[1] else
                          "(b) consistent with the law" if pred >= B1_CI[0] else "(c) below the CI: medoid less central"}
    order = ["sample0", "medoid_2", "medoid_3", "medoid_5", "medoid_10", "dR_sample0_minus_medoid10", "base_m"]
    for g in res["groups"]:
        print(f"== {g} ({res['groups'][g]['episodes']} episodes)")
        for k in order:
            m, lo, hi = res["groups"][g][k]
            print(f"   {k:26s} {m:.4f} [{lo:.4f}; {hi:.4f}]")
    print("rule:", json.dumps(res["rule"]))
    Path(args.out).write_text(json.dumps(res, indent=1) + "\n")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
