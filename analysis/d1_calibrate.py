#!/usr/bin/env python3
"""D1 calibration on VLABench (pre-registered in results/experiments.json, experiment L2, d1_rule.calibration).

In-sample data only: the state banks of vclu:medoid_h8 (C0), 5 tracks pooled (T3's renamed tasks are mapped back to
their primitive names). Per task D1 = analysis/multimodality.run (unchanged definition). Then
  validity V : D1(select_toy) >= 2 x median D1 of the 9 other tasks   (if not: L2's D1 test is declared uninformative)
  threshold  : tau = (D1(select_toy) + median D1 of the other 9) / 2
Writes results/vlabench/cluster/D1_calibration.json, which analysis/libero_l2.py (and later B1, X1) read unchanged.

  python analysis/d1_calibrate.py                       # needs all 10 tasks in data/cluster/vlabench/T*/medoid_h8
  python analysis/d1_calibrate.py --allow-partial       # preview on what has arrived (not written as the calibration)
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "flowbased_aac"))
import multimodality as mm  # noqa: E402
from flowbased_aac.vlabench import common  # noqa: E402

TASKS = [
    "add_condiment",
    "insert_flower",
    "select_book",
    "select_chemistry_tube",
    "select_drink",
    "select_fruit",
    "select_mahjong",
    "select_painting",
    "select_poker",
    "select_toy",
]
ALIAS_BACK = {v: k for d in common.TRACK_TASK_ALIASES.values() for k, v in d.items()}
OUT = ROOT / "results" / "vlabench" / "cluster" / "D1_calibration.json"


def sha1(p: Path) -> str:
    return hashlib.sha1(p.read_bytes()).hexdigest()


def canonical_task(path: str) -> str:
    t = mm.task_of(path)
    return ALIAS_BACK.get(t, t)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bank-root", default=str(ROOT / "data" / "cluster" / "vlabench"))
    ap.add_argument("--allow-partial", action="store_true")
    args = ap.parse_args()
    reg = json.loads((ROOT / "results" / "experiments.json").read_text())
    rule = next(e for e in reg["experiments"] if e["id"] == "L2")["d1_rule"]
    code_ok = sha1(ROOT / rule["code"]) == rule["code_sha1"]
    paths = [
        p for tr in ["T1", "T2", "T3", "T4", "T6"] for p in mm.bank_files(str(Path(args.bank_root) / tr / "medoid_h8"))
    ]
    tasks = mm.run(paths, "absolute", 20, task_key=canonical_task)
    missing = [t for t in TASKS if t not in tasks]
    if missing and not args.allow_partial:
        print(f"missing tasks {missing} ({len(paths)} bank files): C0 not complete; use --allow-partial for a preview")
        return 1
    toy = tasks.get("select_toy", {}).get("D1", float("nan"))
    rest = [tasks[t]["D1"] for t in TASKS if t != "select_toy" and t in tasks]
    med = statistics.median(rest) if rest else float("nan")
    res = {
        "source": "vclu:medoid_h8 (C0), 5 tracks pooled",
        "files": len(paths),
        "code_sha1_matches_registration": code_ok,
        "tasks": tasks,
        "D1_select_toy": toy,
        "median_D1_other9": med,
        "V": bool(toy >= 2 * med),
        "tau": (toy + med) / 2,
        "partial": bool(missing),
        "missing": missing,
    }
    text = json.dumps(res, indent=1)
    print(text)
    if missing:
        print("partial: not written")
        return 0
    if not code_ok:
        print("multimodality.py differs from the registered sha1: not written")
        return 2
    OUT.write_text(text + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
