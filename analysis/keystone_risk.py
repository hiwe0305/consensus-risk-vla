#!/usr/bin/env python3
"""S9 (post hoc, 14/12): does a selector from outside the medoid family follow the risk--success relation?

Two selectors that execute a sample of the policy but were not used to fit or test the relation, on the nine
non-select_toy VLABench tasks with pi0.5:

  keystone   our re-implementation of KeyStone (ccs.select_keystone), run in the exploratory V2 on the workstation
             (keystone_h8 against medoid_h8, same seeds). Its held-out risk was never measured; we measure it here at
             the D3 probe decisions with the construction of medoid_risk.py (pool = the 20 stored samples, held-out
             reference = warm[10:20], R_rel normalised by the mean risk of the 30 warm pool samples).
             KeyStone selects in the policy's normalised delta space, which the probe did not store. Within one decision
             all samples share the state, so normalised differences are W * (absolute differences), W = 2/(q99 - q01)
             of the checkpoint's action statistics (OpenPI quantile normalisation; file below). Euler angles: 'unwrap'
             maps each sample to within pi of sample 0 (the model space does not wrap), 'raw' keeps the wrapped
             absolute angles. The two bracket the reconstruction error; neither is the exact space of the run.
  ampmedoid  the amplitude-preserving medoid of H1 on VLABench (cluster, same seeds as medoid_h8); its bank-based
             R_rel is in Table 12 (path_threshold.py), so only the comparison is computed here.

Prediction from the relation: difference to the medoid = slope x (R_rel(selector) - R_rel(medoid)), slope -43.4
(probe construction) or -47 (bank construction). Episode differences: paired, stratified bootstrap (build_readme).

Norm stats: https://huggingface.co/VLABench/pi05-primitive-10task, assets/vlabench/vlabench_ft_primitive/norm_stats.json
(copied to results/vlabench/pi05_primitive_norm_stats.json).

  python analysis/keystone_risk.py  ->  results/vlabench/cluster/keystone_risk.json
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
OUT = ROOT / "results" / "vlabench" / "cluster" / "keystone_risk.json"
NORM = ROOT / "results" / "vlabench" / "pi05_primitive_norm_stats.json"
SLOPE_PROBE, SLOPE_BANK = -43.4, -47.0
AMP_DELTA_R_BANK = 0.797 - 0.768  # Table 12, VLABench nine tasks: q = 0.3 rule against the medoid
N_BOOT = 2000


def keystone_space(samples: np.ndarray, W: np.ndarray, mode: str) -> np.ndarray:
    """Absolute pose samples (N, H, 7) of one decision -> KeyStone's normalised space, up to a common offset.

    mode 'unwrap': Euler angles mapped to within pi of sample 0 (the normalised deltas do not wrap);
    mode 'raw': wrapped absolute angles kept."""
    X = np.asarray(samples, float).copy()
    if mode == "unwrap":
        X[..., 3:6] = X[0:1, :, 3:6] + (X[..., 3:6] - X[0:1, :, 3:6] + np.pi) % (2 * np.pi) - np.pi
    elif mode != "raw":
        raise ValueError(mode)
    return X * W


def main() -> int:
    import build_readme as br
    import medoid_risk as mr
    from flowbased_aac.ccs import _pose_distance, select_keystone

    ns = json.loads(NORM.read_text())["norm_stats"]["actions"]
    W = 2.0 / (np.array(ns["q99"][:7]) - np.array(ns["q01"][:7]) + 1e-6)
    per_ep = {"medoid": [], "unwrap": [], "raw": []}
    same = {"unwrap": [], "raw": []}
    for f in sorted(glob.glob(str(ROOT / "data" / "cluster" / "vlabench" / "d3_probe" / "*.npz"))):
        z = np.load(f)
        if mr.ALIAS_BACK.get(str(z["task"]), str(z["task"])) == "select_toy":
            continue
        ep = {k: [] for k in per_ep}
        for j in range(len(z["decisions"])):
            warm, stored = z["warm"][j], z["stored_samples"][j]
            pool, ref = np.concatenate([stored, warm[:10]]), warm[10:]
            base = float(np.mean([mr.dist(p, ref).mean() for p in pool]))
            S = pool[:20]
            R = lambda i: float(mr.dist(S[i], ref).mean()) / base
            pre = np.asarray(S, float)[:, :8]
            m0 = int(np.argmin(_pose_distance(pre[:, None], pre[None], 0.05, "euler").sum(axis=1)))
            ep["medoid"].append(R(m0))
            for mode in ("unwrap", "raw"):
                k = int(select_keystone(keystone_space(S, W, mode))["index"])
                ep[mode].append(R(k))
                same[mode].append(k == m0)
        for k in per_ep:
            per_ep[k].append(float(np.mean(ep[k])))

    rng = np.random.default_rng(0)
    arr = {k: np.array(v) for k, v in per_ep.items()}
    idx = rng.integers(0, len(arr["medoid"]), size=(N_BOOT, len(arr["medoid"])))
    out = {
        "episodes": len(arr["medoid"]),
        "decisions": int(len(same["raw"])),
        "R_rel_medoid": round(float(arr["medoid"].mean()), 4),
        "keystone": {},
    }

    reg = json.loads((ROOT / "results" / "experiments.json").read_text())
    data = br.Data(reg)
    nine = {"exclude_tasks": ["select_toy"]}
    ks = br.compare(data, "v5090:keystone_h8", "v5090:medoid_h8", nine)
    amp = br.compare(data, "vclu:ampmedoid_h8", "vclu:medoid_h8", nine)
    for mode in ("unwrap", "raw"):
        d = arr[mode] - arr["medoid"]
        boot = d[idx].mean(axis=1)
        out["keystone"][mode] = {
            "R_rel": round(float(arr[mode].mean()), 4),
            "delta_R": round(float(d.mean()), 4),
            "delta_R_ci": [round(float(np.percentile(boot, 2.5)), 4), round(float(np.percentile(boot, 97.5)), 4)],
            "same_pick_as_medoid": round(float(np.mean(same[mode])), 3),
            "predicted_diff": round(SLOPE_PROBE * float(d.mean()), 2),
        }
    out["keystone_observed_nine_tasks"] = {k: round(ks[k], 2) for k in ("diff", "lo", "hi", "ra", "rb")} | {
        "n": ks["n"]
    }
    out["ampmedoid"] = {
        "delta_R_bank": round(AMP_DELTA_R_BANK, 3),
        "predicted_diff": round(SLOPE_BANK * AMP_DELTA_R_BANK, 2),
        "observed_nine_tasks": {k: round(amp[k], 2) for k in ("diff", "lo", "hi")} | {"n": amp["n"]},
    }
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
