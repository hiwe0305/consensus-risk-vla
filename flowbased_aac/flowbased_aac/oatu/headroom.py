#!/usr/bin/env python3
"""OATU E1 step 3: oracle selection headroom over the medoid, on held-out repeats (doc Algorithm 5, sections 7 E1, 8.3).

Per decision d with candidate set C_d (medoid included) and repeats r = 1..R valid for every kept candidate:

  Y[j, r]          outcome of branch (j, r): primary terminal_success (0/1), secondary task_progress
  naive            max_j mean_r Y[j, :] - mean_r Y[med, :]                    (in-sample: winner's curse, biased up)
  held-out         for each repeat e: j*_e = argmax_j mean_{r != e} Y[j, r]  (ties: lowest index, doc; or medoid)
                   headroom_d = mean_e (Y[j*_e, e] - Y[med, e])               (leave-one-repeat-out cross-fitting)
  role diffs       mean_r Y[j, :] - mean_r Y[med, :] for j with role sample0 / second_mode / outlier / random

Aggregates are means over decisions with 95% percentile CIs from a bootstrap that resamples SOURCE EPISODES (several
decisions of one episode share state; doc 8.1). Kept candidates: a non-medoid candidate with any invalid branch is
dropped; invalid medoid repeats drop that repeat for the whole decision; decisions with < 2 common repeats are excluded
from held-out headroom (counted). With the smoke candidate subset the result is NOT the N = 20 oracle headroom.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT / "flowbased_aac") not in sys.path:
    sys.path.insert(0, str(_ROOT / "flowbased_aac"))

from flowbased_aac.oatu.records import BranchOutcome, CandidateRecord, DecisionRecord, RecordStore  # noqa: E402

ROLES = ("sample0", "second_mode", "outlier", "random")


def stable_argmax(values: Sequence[float], ids: Sequence[int], tie: str, medoid: int) -> int:
    v = np.asarray(values, dtype=np.float64)
    best = np.flatnonzero(v >= v.max() - 1e-12)
    tied = [ids[i] for i in best]
    if tie == "medoid" and medoid in tied:
        return medoid
    return min(tied)


def decision_matrix(outs: List[BranchOutcome], medoid: int, metric: str):
    """-> (candidate ids, repeat ids, M [C, R]) or (None, reason)."""

    by: Dict[int, Dict[int, BranchOutcome]] = defaultdict(dict)
    for o in outs:
        by[o.candidate_index][o.continuation_seed] = o
    if medoid not in by:
        return None, "medoid_missing"
    reps = sorted(r for r, o in by[medoid].items() if o.branch_valid)
    keep = [medoid]
    for j in sorted(by):
        if j == medoid:
            continue
        if all(r in by[j] and by[j][r].branch_valid for r in reps):
            keep.append(j)
    keep.sort()
    if len(keep) < 2:
        return None, "no_valid_alternative"
    val = lambda o: float(o.terminal_success) if metric == "success" else float(o.task_progress)
    M = np.array([[val(by[j][r]) for r in reps] for j in keep], dtype=np.float64)
    return (keep, reps, M), None


def heldout_headroom(keep: List[int], M: np.ndarray, medoid: int, tie: str = "lowest_index") -> Tuple[float, List[int]]:
    R = M.shape[1]
    if R < 2:
        raise ValueError("held-out headroom needs >= 2 repeats")
    m = keep.index(medoid)
    hs, picks = [], []
    for e in range(R):
        fit = np.delete(M, e, axis=1).mean(axis=1)
        j = stable_argmax(fit, keep, tie, medoid)
        picks.append(j)
        hs.append(M[keep.index(j), e] - M[m, e])
    return float(np.mean(hs)), picks


def naive_headroom(keep: List[int], M: np.ndarray, medoid: int) -> float:
    q = M.mean(axis=1)
    return float(q.max() - q[keep.index(medoid)])


def cluster_bootstrap(values: Sequence[float], clusters: Sequence[str], n_boot: int = 2000, seed: int = 0):
    v = np.asarray(values, dtype=np.float64)
    if v.size == 0:
        return {"n": 0, "mean": None, "lo": None, "hi": None, "clusters": 0}
    cl = np.asarray(clusters)
    uniq = np.unique(cl)
    groups = [v[cl == c] for c in uniq]
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        stats.append(np.concatenate([groups[i] for i in pick]).mean())
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return {
        "n": int(v.size),
        "mean": round(float(v.mean()), 4),
        "lo": round(float(lo), 4),
        "hi": round(float(hi), 4),
        "clusters": int(len(uniq)),
    }


def protocol_selection(cdir: Path, bdir: Path) -> set:
    """Decision ids the branch run's --decisions spec selects (re-evaluated with the current, fixed selection code)."""

    from flowbased_aac.oatu.branch import select_decisions

    a = json.loads((bdir / "args.json").read_text())
    decs = RecordStore(cdir / "decisions.jsonl", DecisionRecord).read()
    eps = {
        json.loads(l)["source_episode_id"]: json.loads(l)
        for l in (cdir / "episodes.jsonl").read_text().splitlines()
        if l.strip()
    }
    decs = [d for d in decs if d.source_episode_id in eps]
    return {d.decision_id for d in select_decisions(decs, a["decisions"], a["policy_seed"], eps)}


def analyze(
    collect_dir, branch_dir, delta: float, n_boot: int, seed: int, restrict_to_selection: bool = False
) -> Dict[str, object]:
    """``collect_dir`` / ``branch_dir``: one path each, or equal-length lists (pooled, e.g. one pair per track)."""

    cdirs = [Path(collect_dir)] if isinstance(collect_dir, (str, Path)) else [Path(c) for c in collect_dir]
    bdirs = [Path(branch_dir)] if isinstance(branch_dir, (str, Path)) else [Path(b) for b in branch_dir]
    if len(cdirs) != len(bdirs):
        raise ValueError("need one collect dir per branch dir")
    decs: Dict[str, DecisionRecord] = {}
    roles: Dict[Tuple[str, int], Tuple[str, ...]] = {}
    episodes: Dict[str, dict] = {}
    by_dec: Dict[str, List[BranchOutcome]] = defaultdict(list)
    outside: set = set()
    for cdir, bdir in zip(cdirs, bdirs):
        for d in RecordStore(cdir / "decisions.jsonl", DecisionRecord).read():
            decs[d.decision_id] = d
        for c in RecordStore(cdir / "candidates.jsonl", CandidateRecord).read():
            roles[(c.decision_id, c.candidate_index)] = c.roles
        for l in (cdir / "episodes.jsonl").read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                episodes[r["source_episode_id"]] = r
        allowed = protocol_selection(cdir, bdir) if restrict_to_selection else None
        for o in RecordStore(bdir / "outcomes.jsonl", BranchOutcome).read():
            if allowed is not None and o.decision_id not in allowed:
                outside.add(o.decision_id)
                continue
            by_dec[o.decision_id].append(o)

    rows, excluded = [], Counter()
    if outside:
        excluded["outside_protocol_selection"] = len(outside)
    invalid_by_role, total_by_role = Counter(), Counter()
    varying, cells = 0, 0
    for did, os_ in sorted(by_dec.items()):
        d = decs[did]
        for o in os_:
            rl = roles.get((did, o.candidate_index)) or ("other",)
            for r in rl:
                total_by_role[r] += 1
                invalid_by_role[r] += int(not o.branch_valid)
        res = {}
        for metric in ("success", "progress"):
            mat, why = decision_matrix(os_, d.medoid_index, metric)
            if mat is None:
                excluded[why] += 1 if metric == "success" else 0
                res = None
                break
            res[metric] = mat
        if res is None:
            continue
        keep, reps, M = res["success"]
        Mp = res["progress"][2]
        cells += M.shape[0]
        varying += int(np.sum(M.max(axis=1) != M.min(axis=1)))
        row = {
            "decision_id": did,
            "source_episode_id": d.source_episode_id,
            "task": d.task_id,
            "track": d.track_or_suite,
            "decision_index": d.decision_index,
            "decision_step": d.decision_step,
            "phase": d.strata.get("phase"),
            "source_success": bool(episodes[d.source_episode_id]["success"]),
            "n_candidates": len(keep),
            "N": d.N,
            "n_repeats": len(reps),
            "medoid": d.medoid_index,
            "Q_medoid": round(float(M[keep.index(d.medoid_index)].mean()), 4),
            "Q_best_in_sample": round(float(M.mean(axis=1).max()), 4),
            "naive_headroom": round(naive_headroom(keep, M, d.medoid_index), 4),
            "naive_headroom_progress": round(naive_headroom(keep, Mp, d.medoid_index), 4),
        }
        best = keep[int(np.argmax(M.mean(axis=1)))]
        row["best_in_sample_roles"] = "+".join(roles.get((did, best), ())) or "other"
        row["strictly_better_exists"] = bool(M.mean(axis=1).max() > row["Q_medoid"] + 1e-12)
        if len(reps) >= 2:
            for tie in ("lowest_index", "medoid"):
                hh, picks = heldout_headroom(keep, M, d.medoid_index, tie)
                row[f"heldout_headroom_{tie}"] = round(hh, 4)
                row[f"heldout_picks_{tie}"] = "|".join(map(str, picks))
            row["heldout_headroom_progress"] = round(heldout_headroom(keep, Mp, d.medoid_index)[0], 4)
        else:
            excluded["lt_2_repeats_heldout"] += 1
        for role in ROLES:
            js = [j for j in keep if role in roles.get((did, j), ()) and j != d.medoid_index]
            if js:
                row[f"diff_{role}"] = round(float(np.mean([M[keep.index(j)].mean() for j in js]) - row["Q_medoid"]), 4)
        rows.append(row)

    def agg(key: str, sub: List[dict]):
        vals = [(r[key], r["source_episode_id"]) for r in sub if r.get(key) is not None]
        return cluster_bootstrap([v for v, _ in vals], [c for _, c in vals], n_boot, seed)

    hkey = "heldout_headroom_lowest_index"
    summary = {
        "n_decisions": len(rows),
        "n_episodes": len({r["source_episode_id"] for r in rows}),
        "excluded": dict(excluded),
        "candidate_set": "subset"
        if rows and max(r["n_candidates"] for r in rows) < max(r["N"] for r in rows)
        else "all_N",
        "candidates_per_decision": sorted(Counter(r["n_candidates"] for r in rows).items()),
        "repeats_per_decision": sorted(Counter(r["n_repeats"] for r in rows).items()),
        "Q_medoid": agg("Q_medoid", rows),
        "heldout_headroom": agg(hkey, rows),
        "heldout_headroom_medoid_tie": agg("heldout_headroom_medoid", rows),
        "naive_headroom_BIASED": agg("naive_headroom", rows),
        "heldout_headroom_progress": agg("heldout_headroom_progress", rows),
        "frac_heldout_gt_0": round(float(np.mean([r[hkey] > 0 for r in rows if hkey in r])), 4) if rows else None,
        "frac_heldout_gt_delta": round(float(np.mean([r[hkey] > delta for r in rows if hkey in r])), 4)
        if rows
        else None,
        "delta": delta,
        "frac_strictly_better_in_sample": round(float(np.mean([r["strictly_better_exists"] for r in rows])), 4)
        if rows
        else None,
        "best_in_sample_role": dict(Counter(r["best_in_sample_roles"] for r in rows if r["strictly_better_exists"])),
        "role_diff_vs_medoid": {role: agg(f"diff_{role}", rows) for role in ROLES},
        "repeat_variability": {
            "cells": cells,
            "cells_with_varying_outcome": varying,
            "frac": round(varying / cells, 4) if cells else None,
        },
        "invalid_branches_by_role": {r: f"{invalid_by_role[r]}/{total_by_role[r]}" for r in sorted(total_by_role)},
        "strata": {},
    }
    for name, fn in (
        ("source_success", lambda r: str(r["source_success"])),
        ("phase", lambda r: str(r["phase"])),
        ("task", lambda r: r["task"]),
        ("track", lambda r: r["track"]),
    ):
        groups: Dict[str, List[dict]] = defaultdict(list)
        for r in rows:
            groups[fn(r)].append(r)
        summary["strata"][name] = {
            g: {"heldout_headroom": agg(hkey, sub), "Q_medoid": agg("Q_medoid", sub)}
            for g, sub in sorted(groups.items())
        }
    return {"summary": summary, "rows": rows}


def fmt(s: Optional[dict]) -> str:
    if not s or s.get("mean") is None:
        return "n/a"
    return f"{s['mean']:+.3f} [{s['lo']:+.3f}, {s['hi']:+.3f}] (n={s['n']}, episodes={s['clusters']})"


def write_report(res: Dict[str, object], out: Path) -> None:
    s = res["summary"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "headroom_summary.json").write_text(json.dumps(s, indent=2) + "\n")
    rows = res["rows"]
    if rows:
        cols = sorted({k for r in rows for k in r}, key=lambda k: (k != "decision_id", k))
        with open(out / "headroom_per_decision.csv", "w", newline="") as h:
            w = csv.DictWriter(h, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
    subset = s["candidate_set"] == "subset"
    L = [
        "# OATU E1: counterfactual candidate headroom over the medoid",
        "",
        f"Decisions: {s['n_decisions']} from {s['n_episodes']} source episodes; excluded: {s['excluded'] or 'none'}.",
        f"Candidates per decision: {s['candidates_per_decision']}; repeats per decision: {s['repeats_per_decision']}.",
        "",
        (
            "**Candidate SUBSET (smoke roles), not the N = 20 pool: this is NOT the oracle headroom of N = 20.**"
            if subset
            else "All N candidates per decision."
        ),
        "",
        "Primary outcome: terminal task success at the decision's common evaluation step (max episode length), "
        "continuation = frozen medoid_h8 with common seeds per repeat. Repeats also differ by EGL render noise "
        "(~2 pixels by 1 level in ~5% of renders, not seedable), which the policy can amplify, so pairing across "
        "candidates is approximate. CIs: 95%, bootstrap over source episodes.",
        "",
        "| quantity | estimate [95% CI] |",
        "|---|---|",
        f"| Q(medoid) | {fmt(s['Q_medoid'])} |",
        f"| held-out oracle headroom (ties -> lowest index, doc) | {fmt(s['heldout_headroom'])} |",
        f"| held-out oracle headroom (ties -> medoid) | {fmt(s['heldout_headroom_medoid_tie'])} |",
        f"| naive in-sample headroom (BIASED, winner's curse) | {fmt(s['naive_headroom_BIASED'])} |",
        f"| held-out headroom, secondary outcome task_progress | {fmt(s['heldout_headroom_progress'])} |",
        "",
        f"Fraction of decisions with held-out headroom > 0: {s['frac_heldout_gt_0']}; > delta = {s['delta']}: "
        f"{s['frac_heldout_gt_delta']} (delta not validated; pre-register before the confirmatory run).",
        f"Fraction with a strictly better candidate in-sample: {s['frac_strictly_better_in_sample']}; "
        f"its role: {s['best_in_sample_role']}.",
        "",
        "Paired difference vs medoid by candidate role (mean_r Y_j - mean_r Y_med):",
        "",
        "| role | diff [95% CI] |",
        "|---|---|",
    ]
    L += [f"| {r} | {fmt(v)} |" for r, v in s["role_diff_vs_medoid"].items()]
    rv = s["repeat_variability"]
    L += [
        "",
        f"Repeat variability: {rv['cells_with_varying_outcome']}/{rv['cells']} (decision, candidate) cells have "
        f"outcomes that differ across continuation repeats (frac {rv['frac']}). If this is near 0 the repeats carry "
        "little independent information (doc 8.3) and held-out headroom degenerates to the in-sample value.",
        f"Invalid branches by role: {s['invalid_branches_by_role']}.",
        "",
        "## Strata (held-out headroom)",
        "",
    ]
    for name, groups in s["strata"].items():
        L += [f"### {name}", "", "| group | held-out headroom | Q(medoid) |", "|---|---|---|"]
        L += [f"| {g} | {fmt(v['heldout_headroom'])} | {fmt(v['Q_medoid'])} |" for g, v in groups.items()]
        L.append("")
    L += [
        "## Reading this (doc [STOP E1])",
        "",
        "Continue to E2 only if held-out headroom is practically large with a CI that excludes negligible effects in "
        "the target phases; otherwise stop candidate reranking. Smoke results check plumbing, not the hypothesis.",
    ]
    (out / "REPORT_E1.md").write_text("\n".join(L) + "\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--branch-dir", required=True, nargs="+", help="one or more branch dirs (pooled)")
    ap.add_argument("--collect-dir", default=None, nargs="+", help="default: from each <branch-dir>/args.json")
    ap.add_argument("--delta", type=float, default=0.25)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261122)
    ap.add_argument("--out", default=None, help="default: the (single) branch dir; required for several")
    ap.add_argument(
        "--restrict-to-selection",
        action="store_true",
        help="analyze only decisions the --decisions spec selects with the current selection code",
    )
    args = ap.parse_args(argv)
    bdirs = [Path(b).resolve() for b in args.branch_dir]
    cdirs = (
        [Path(c) for c in args.collect_dir]
        if args.collect_dir
        else [Path(json.loads((b / "args.json").read_text())["collect_dir"]) for b in bdirs]
    )
    if len(bdirs) > 1 and not args.out:
        raise SystemExit("--out is required when pooling several branch dirs")
    res = analyze(cdirs, bdirs, args.delta, args.bootstrap, args.seed, args.restrict_to_selection)
    bdir = bdirs[0]
    write_report(res, Path(args.out) if args.out else bdir)
    print(
        json.dumps(
            {
                k: res["summary"][k]
                for k in ("n_decisions", "heldout_headroom", "naive_headroom_BIASED", "repeat_variability")
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
