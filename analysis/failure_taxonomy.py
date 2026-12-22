#!/usr/bin/env python3
"""S3 (post hoc, 08/12): what kind of failure does selection remove?  Answers a reviewer's request to split the
VLABench failures (98-100% end in a time-out) by what the robot achieved before the time-out.

VLABench's official scores per episode (eval_vlabench.py): intention = 1 if the gripper reached the correct target
object (env.get_intention_score(0.1)), progress = share of the task's sub-conditions satisfied. Categories:

  success                     the task condition holds
  wrong_or_no_target          failure, the correct object was never reached (intention 0, progress 0)
  target_reached_no_subgoal   failure, the correct object was reached but no sub-condition holds (e.g. failed grasp)
  partial_then_timeout        failure, the correct object was reached and some sub-conditions hold
  partial_without_target      failure, some sub-condition holds without the intention flag (rare)

Paired by episode (same seeds), nine non-select_toy tasks; 95% bootstrap CI stratified by track x task.

  python analysis/failure_taxonomy.py  ->  results/vlabench/cluster/failure_taxonomy.json
"""

from __future__ import annotations

import csv
import glob
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "vlabench" / "cluster" / "failure_taxonomy.json"
CATS = ("success", "wrong_or_no_target", "target_reached_no_subgoal", "partial_then_timeout", "partial_without_target")
RUNS = {"pi05": ROOT / "results" / "vlabench" / "cluster", "pi0": ROOT / "results" / "vlabench" / "cluster_pi0"}
ARMS = {
    "pi05": ("sample0_h8", "medoid_h8", "rejrand_h8", "cold50_h8", "cold50medoid_h8", "mean_h8"),
    "pi0": ("sample0_h8", "medoid_h8", "cold50_h8", "cold50medoid_h8"),
}


def category(success: int, intention: float, progress: float) -> str:
    if success:
        return "success"
    if progress > 0:
        return "partial_then_timeout" if intention > 0 else "partial_without_target"
    return "target_reached_no_subgoal" if intention > 0 else "wrong_or_no_target"


def load(run: Path, arm: str) -> dict:
    out = {}
    for f in glob.glob(str(run / "T*" / arm / "*" / "episodes.csv")):
        for r in csv.DictReader(open(f)):
            if r["task"] == "select_toy" or r.get("error"):
                continue
            out[(r["track"], r["task"], int(r["episode"]))] = (
                int(r["success"]),
                float(r["intention_score"]),
                float(r["progress_score"]),
            )
    return out


def paired_diff(a: np.ndarray, b: np.ndarray, strata: list, rng, B: int = 2000) -> list:
    d = a - b
    bs = [np.concatenate([d[s][rng.integers(0, len(s), len(s))] for s in strata]).mean() for _ in range(B)]
    return [
        round(100 * float(d.mean()), 1),
        round(100 * float(np.percentile(bs, 2.5)), 1),
        round(100 * float(np.percentile(bs, 97.5)), 1),
    ]


def main() -> int:
    rng = np.random.default_rng(0)
    res = {"note": "post hoc (S3); nine tasks; shares in % of episodes; diffs vs sample0 paired by episode", "runs": {}}
    for run, arms in ARMS.items():
        data = {a: load(RUNS[run], a) for a in arms}
        keys = sorted(set.intersection(*[set(d) for d in data.values()]))
        st = {}
        for i, k in enumerate(keys):
            st.setdefault(k[:2], []).append(i)
        strata = [np.array(v) for v in st.values()]
        cats = {a: np.array([category(*data[a][k]) for k in keys]) for a in arms}
        out = {"episodes": len(keys), "arms": {}}
        for a in arms:
            c = cats[a]
            out["arms"][a] = {
                "share": {x: round(100 * float((c == x).mean()), 1) for x in CATS},
                "intention_rate": round(100 * float(np.mean([data[a][k][1] > 0 for k in keys])), 1),
                "mean_progress": round(float(np.mean([data[a][k][2] for k in keys])), 3),
            }
            if a != "sample0_h8":
                ref = cats["sample0_h8"]
                out["arms"][a]["diff_vs_sample0"] = {
                    x: paired_diff((c == x).astype(float), (ref == x).astype(float), strata, rng) for x in CATS
                }
                ia = np.array([data[a][k][1] > 0 for k in keys], float)
                ib = np.array([data["sample0_h8"][k][1] > 0 for k in keys], float)
                out["arms"][a]["diff_vs_sample0"]["intention_rate"] = paired_diff(ia, ib, strata, rng)
        res["runs"][run] = out
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    for run, out in res["runs"].items():
        print(f"== {run} ({out['episodes']} episodes)")
        for a, v in out["arms"].items():
            print(f"  {a:16s}", v["share"], "intent", v["intention_rate"], "prog", v["mean_progress"])
            if "diff_vs_sample0" in v:
                print("     diff", v["diff_vs_sample0"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
