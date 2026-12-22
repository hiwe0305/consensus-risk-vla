#!/usr/bin/env python3
"""G1 (post hoc, descriptive, 08/12): does a pose-only medoid ignore the gripper?

The medoid's distance d uses end-effector position and orientation only (flowbased_aac/ccs.py, VARIANTS['medoid'] has no
gripper vote). A reviewer's concern: two chunks with similar poses but different gripper timing count as close, so the
medoid could execute a chunk that closes the gripper earlier or later than most samples. From the state banks (20
samples per decision, index of the executed sample) we measure, over the executed prefix h:

  contested          share of decisions in which the 20 samples do not all share one open/close sequence
  pick_off_majority  share of contested decisions in which the executed sample departs from the per-step majority
  random_off_major.  the same for a sample drawn uniformly from the 20 (what selection without regard to the gripper
                     would give if gripper and pose were unrelated)

Gripper state: VLABench open iff value >= 0.1; LIBERO and RoboCasa (robosuite) open iff value < 0 (ccs._gripper_open).

  python analysis/gripper_consensus.py  ->  results/gripper_consensus.json
"""

from __future__ import annotations

import glob
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "flowbased_aac"))
OUT = ROOT / "results" / "gripper_consensus.json"
D = ROOT / "data" / "cluster"
# name -> (glob of bank files, prefix h, action space, gripper column)
GROUPS = {
    "vlabench_pi05_medoid_h8": (D / "vlabench" / "T*" / "medoid_h8" / "*" / "state_bank" / "*.npz", 8, "absolute", 6),
    "vlabench_pi0_medoid_h8": (
        D / "vlabench_pi0" / "T*" / "medoid_h8" / "*" / "state_bank" / "*.npz",
        8,
        "absolute",
        6,
    ),
    "libero10_pi05_medoid_h8": (
        D / "libero" / "libero_10" / "medoid_h8" / "state_bank" / "*.npz",
        8,
        "libero_delta",
        6,
    ),
    "libero10_pi0_medoid_h8": (
        D / "libero_pi0" / "libero_10" / "medoid_h8" / "state_bank" / "*.npz",
        8,
        "libero_delta",
        6,
    ),
    "robocasa_medoid_h50": (D / "robocasa" / "medoid_h50" / "*" / "state_bank" / "*.npz", 50, "libero_delta", 6),
    "robocasa_ampmedoid_h50": (D / "robocasa" / "ampmedoid_h50" / "*" / "state_bank" / "*.npz", 50, "libero_delta", 6),
}


def decision_stats(g_open: np.ndarray, pick: int) -> dict:
    """g_open: (N samples, h steps) bool open state. Per-step majority: exact ties count as open, or (skip_ties) are
    left out because they express no majority."""
    g = np.asarray(g_open, dtype=bool)
    frac = g.mean(axis=0)
    away = g != (frac >= 0.5)[None]
    off, off_skip = away.any(axis=1), (away & (frac != 0.5)[None]).any(axis=1)  # departs from the majority at some step
    contested = bool((g != g[0][None]).any())
    return {
        "contested": contested,
        "pick_off_majority": bool(off[pick]),
        "random_off_majority": float(off.mean()),
        "pick_off_skip_ties": bool(off_skip[pick]),
        "random_off_skip_ties": float(off_skip.mean()),
    }


def recover_pick(samples: np.ndarray, chunk: np.ndarray, tol: float = 1e-5):
    """Index of the sample equal to the executed chunk (LIBERO banks store the chunk, not the index); None if none."""
    err = (
        np.abs(np.asarray(samples, np.float64) - np.asarray(chunk, np.float64)[None])
        .reshape(len(samples), -1)
        .max(axis=1)
    )
    j = int(np.argmin(err))
    return j if err[j] <= tol else None


def _open(x: np.ndarray, space: str) -> np.ndarray:
    return x < 0.0 if space == "libero_delta" else x >= 0.1


def group_stats(pattern: Path, h: int, space: str, col: int, exclude: tuple = ()) -> dict:
    n_dec = n_cont = n_pick = n_pick_skip = n_unmatched = 0
    rand, rand_skip = [], []
    ep_success, ep_minority = [], []
    files = [
        f for f in sorted(glob.glob(str(pattern))) if not f.endswith(".tmp.npz") and not any(e in f for e in exclude)
    ]
    for f in files:
        z = np.load(f)
        samples = z["aac_samples"]
        if "picks" in z.files or "select_index" in z.files:
            picks = [int(p) for p in (z["picks"] if "picks" in z.files else z["select_index"])]
        else:  # LIBERO: recover the index from the executed chunk
            picks = [recover_pick(samples[t], z["chunks"][t]) for t in range(samples.shape[0])]
        minority = False
        for t in range(samples.shape[0]):
            if picks[t] is None:
                n_unmatched += 1
                continue
            s = decision_stats(_open(samples[t, :, :h, col], space), picks[t])
            n_dec += 1
            if s["contested"]:
                n_cont += 1
                n_pick += s["pick_off_majority"]
                rand.append(s["random_off_majority"])
                n_pick_skip += s["pick_off_skip_ties"]
                rand_skip.append(s["random_off_skip_ties"])
                minority |= s["pick_off_majority"]
        ep_success.append(bool(z["success"]))
        ep_minority.append(minority)
    ep_success, ep_minority = np.array(ep_success), np.array(ep_minority)
    res = {
        "episodes": len(files),
        "decisions": n_dec,
        "contested_share": round(n_cont / max(n_dec, 1), 4),
        "contested_decisions": n_cont,
        "unmatched_decisions": n_unmatched,
        "pick_off_majority_share": round(n_pick / max(n_cont, 1), 4),
        "random_off_majority_share": round(float(np.mean(rand)) if rand else 0.0, 4),
        "pick_off_skip_ties_share": round(n_pick_skip / max(n_cont, 1), 4),
        "random_off_skip_ties_share": round(float(np.mean(rand_skip)) if rand_skip else 0.0, 4),
        "episodes_with_minority_pick": int(ep_minority.sum()),
    }
    for k, m in (("success_if_minority_pick", ep_minority), ("success_if_no_minority_pick", ~ep_minority)):
        res[k] = round(100 * float(ep_success[m].mean()), 1) if m.any() else None
    return res


def main() -> int:
    out = {
        "note": "post hoc, descriptive (G1); contested = samples disagree on the open/close sequence over the "
        "executed prefix; shares of contested decisions",
        "groups": {},
    }
    for name, (pat, h, space, col) in GROUPS.items():
        out["groups"][name] = group_stats(pat, h, space, col)
        if name.startswith("vlabench"):
            out["groups"][name + "_9tasks"] = group_stats(pat, h, space, col, exclude=("/select_toy/",))
        print(name, json.dumps(out["groups"][name]), flush=True)
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
