#!/usr/bin/env python3
"""D2 candidates (written 2026-12-04 AFTER D1 failed its validity check V on C0; see results/experiments.json, D2).
In-sample data ONLY: the state banks of vclu:medoid_h8 (C0). No per-cell outcome of any arm is read here.

Selection rule, fixed before this script was first run: compute the 4 candidates below per task (5 tracks pooled);
pick the one with the largest ratio  D2(select_toy) / median D2(other 9 tasks); it is valid only if that ratio >= 2
(the same V as D1). If none is valid, no D2 is registered. All 4 candidates are reported, chosen or not.

Per decision, the medoid's 20 samples (first h = 8 steps of each chunk):
  A approach : D1's decision statistic (multimodality.decision_stats, unchanged) restricted to the APPROACH phase =
               decisions taken before the first executed gripper close (gripper < 0.1); every such decision.
  B endpoint : 2-medoids separation test (same R, Gaussian null B = 32, q 95%, m >= 0.2) on the chunk END POSITION
               only (xyz at step 8): where the arm is heading, ignoring the path and the rotation.
  C gripper  : samples disagree on closing the gripper within the chunk: minority of {closes at some step <= 8} vs
               {stays open} >= 0.2 of the 20 samples.
  D any      : per EPISODE, 1 if >= 1 of its D1-multimodal decisions (D1's own 20 evenly spaced decisions).
A, B, C: task value = mean over episodes of the fraction of flagged decisions (B, C on D1's 20 evenly spaced decisions).
"""

from __future__ import annotations

import json
from multiprocessing import Pool
import os
from pathlib import Path
import statistics
import zlib
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "flowbased_aac"))
import multimodality as mm  # noqa: E402
from d1_calibrate import ALIAS_BACK, TASKS  # noqa: E402

H, CLOSE = mm.H, 0.1
BANKS = ROOT / "data" / "cluster" / "vlabench"
OUT = ROOT / "results" / "vlabench" / "cluster" / "D2_candidates.json"


def endpoint_stats(samples: np.ndarray, rng) -> bool:
    e = np.asarray(samples, np.float64)[:, H - 1, :3]
    n = len(e)
    dist = lambda p: np.linalg.norm(p[:, None] - p[None], axis=-1)
    r, m = mm.separation(dist(e))
    mu = e.mean(0)
    xc = e - mu
    null = [mm.separation(dist(mu + (rng.standard_normal((n, n)) / np.sqrt(n - 1)) @ xc))[0] for _ in range(mm.B)]
    return bool(r > np.quantile(null, mm.Q) and m >= mm.MIN_FRAC)


def gripper_split(samples: np.ndarray) -> bool:
    closes = (np.asarray(samples)[:, :H, 6] < CLOSE).any(axis=1)
    return min(closes.mean(), 1 - closes.mean()) >= mm.MIN_FRAC


def episode(path: str):
    rng = np.random.default_rng(zlib.crc32(Path(path).name.encode()))
    z = np.load(path, allow_pickle=False)
    smp, steps = z["aac_samples"], z["decision_steps"]
    g = z["executed_actions"][:, 6]
    first_close = int(np.argmax(g < CLOSE)) if (g < CLOSE).any() else len(g)
    approach = [i for i, s in enumerate(steps) if s < first_close]
    even = np.unique(np.linspace(0, len(smp) - 1, min(len(smp), 20)).round().astype(int))
    need = sorted(set(approach) | set(even.tolist()))
    d1 = {i: mm.decision_stats(smp[i], "absolute", rng)["multimodal"] for i in need}
    return {
        "track": Path(path).parts[-5],
        "task": ALIAS_BACK.get(mm.task_of(path), mm.task_of(path)),
        "A": float(np.mean([d1[i] for i in approach])) if approach else 0.0,
        "B": float(np.mean([endpoint_stats(smp[i], rng) for i in even])),
        "C": float(np.mean([gripper_split(smp[i]) for i in even])),
        "D": float(any(d1[i] for i in even)),
        "D1": float(np.mean([d1[i] for i in even])),
        "n_approach": len(approach),
    }


def main() -> int:
    paths = [p for tr in ["T1", "T2", "T3", "T4", "T6"] for p in mm.bank_files(str(BANKS / tr / "medoid_h8"))]
    with Pool(max(1, (os.cpu_count() or 2) - 1)) as pool:
        eps = pool.map(episode, paths, chunksize=8)
    res = {
        "note": "in-sample (C0 banks only); candidate selection rule in the docstring",
        "episodes": len(eps),
        "candidates": {},
    }
    for c in ["A", "B", "C", "D", "D1"]:
        per_task = {t: float(np.mean([e[c] for e in eps if e["task"] == t])) for t in TASKS}
        per_cell = {
            f"{tr}/{t}": float(np.mean(v))
            for tr in ["T1", "T2", "T3", "T4", "T6"]
            for t in TASKS
            if (v := [e[c] for e in eps if e["task"] == t and e["track"] == tr])
        }
        med = statistics.median(v for t, v in per_task.items() if t != "select_toy")
        ratio = per_task["select_toy"] / med if med > 0 else float("inf")
        toy_rank = sorted(per_task, key=lambda t: -per_task[t]).index("select_toy") + 1
        res["candidates"][c] = {
            "per_task": per_task,
            "per_cell": per_cell,
            "toy": per_task["select_toy"],
            "median_other9": med,
            "ratio": ratio,
            "toy_rank": toy_rank,
            "valid": ratio >= 2,
        }
        print(
            f"{c}: toy {per_task['select_toy']:.3f}  median9 {med:.3f}  ratio {ratio:.2f}  rank {toy_rank}  "
            + " ".join(f"{t[:10]}={v:.3f}" for t, v in per_task.items())
        )
    cands = {c: v for c, v in res["candidates"].items() if c != "D1"}
    best = max(cands, key=lambda c: cands[c]["ratio"])
    res["chosen"] = best if cands[best]["valid"] else None
    print("chosen:", res["chosen"], f"(best ratio {cands[best]['ratio']:.2f})")
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
