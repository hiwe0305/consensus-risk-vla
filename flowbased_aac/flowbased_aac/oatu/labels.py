"""Shared label / statistics helpers for the OATU branch datasets (E1-style runs under outputs/oatu).

pilot_dirs / selected_decisions / labels   E1-style runs: collect_T*/branches_<tag>*, Q = mean over the medoid's repeats
decisions_with_labels                      selected decisions whose medoid is labelled (+ their collect dir)
single_repeat_labels                       runs with one rollout per candidate (e.g. outputs/oatu/random8_r1)
cluster_ci                                 mean with a 95% bootstrap CI over source episodes
concordance                                within-decision pairwise ordering accuracy
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

from flowbased_aac.oatu.records import BranchOutcome, DecisionRecord, RecordStore

TRACKS = ("T1", "T2", "T3", "T4", "T6")


def pilot_dirs(pilot: Path, tag: str = "pilot"):
    out = []
    for tr in TRACKS:
        c = pilot / f"collect_{tr}"
        bds = sorted(d for d in c.glob(f"branches_{tag}*") if (d / "outcomes.jsonl").exists())
        out.append((c, bds))
    return out


def selected_decisions(pilot: Path, tag: str = "pilot") -> Dict[str, DecisionRecord]:
    from flowbased_aac.oatu.headroom import protocol_selection

    out = {}
    for c, bds in pilot_dirs(pilot, tag):
        allowed = protocol_selection(c, c / f"branches_{tag}")
        for d in RecordStore(c / "decisions.jsonl", DecisionRecord).read():
            if d.decision_id in allowed:
                out[d.decision_id] = d
    return out


def labels(pilot: Path, decs: Dict[str, DecisionRecord], tag: str = "pilot"):
    """Q[did][j] = mean terminal success, V = variance, over the medoid's valid repeats; a candidate missing any of
    those repeats (or with an invalid branch there) is dropped -- the same rule as E1 (headroom.decision_matrix)."""

    by: Dict[str, Dict[int, Dict[int, BranchOutcome]]] = defaultdict(lambda: defaultdict(dict))
    for c, bds in pilot_dirs(pilot, tag):
        for b in bds:
            for o in RecordStore(b / "outcomes.jsonl", BranchOutcome).read():
                if o.decision_id in decs and o.continuation_seed >= 0:
                    by[o.decision_id][o.candidate_index][o.continuation_seed] = o
    Q, V, R = {}, {}, {}
    for did, cands in by.items():
        med = decs[did].medoid_index
        reps = sorted(r for r, o in cands.get(med, {}).items() if o.branch_valid)
        Q[did], V[did], R[did] = {}, {}, {}
        for j, rs in cands.items():
            if reps and all(r in rs and rs[r].branch_valid for r in reps):
                y = [float(rs[r].terminal_success) for r in reps]
                Q[did][j], V[did][j], R[did][j] = float(np.mean(y)), float(np.var(y)), len(y)
    return Q, V, R


def collect_dirs(root: Path) -> List[Path]:
    return [root / f"collect_{t}" for t in TRACKS if (root / f"collect_{t}").exists()]


def read_decisions(c: Path) -> Dict[str, DecisionRecord]:
    return {d.decision_id: d for d in RecordStore(c / "decisions.jsonl", DecisionRecord).read()}


def single_repeat_labels(root: Path, tag: str) -> Dict[str, Dict[int, float]]:
    """Y[did][j] = terminal success of repeat 0 (valid branches only); decisions whose medoid branch is missing or
    invalid are dropped (as E1)."""

    by: Dict[str, Dict[int, BranchOutcome]] = defaultdict(dict)
    for c in collect_dirs(root):
        for b in sorted(c.glob(f"branches_{tag}*")):
            if (b / "outcomes.jsonl").exists():
                for o in RecordStore(b / "outcomes.jsonl", BranchOutcome).read():
                    if o.continuation_seed == 0:  # continuation_seed = repeat id r
                        by[o.decision_id][o.candidate_index] = o
    decs = {}
    for c in collect_dirs(root):
        decs.update(read_decisions(c))
    Y = {}
    for did, cands in by.items():
        med = decs[did].medoid_index
        if med in cands and cands[med].branch_valid:
            Y[did] = {j: float(o.terminal_success) for j, o in cands.items() if o.branch_valid}
    return Y


def decisions_with_labels(pilot: Path, tag: str = "pilot"):
    decs = selected_decisions(pilot, tag)
    Q, _, _ = labels(pilot, decs, tag)
    cdir = {}
    for c, _ in pilot_dirs(pilot, tag):
        for d in RecordStore(c / "decisions.jsonl", DecisionRecord).read():
            cdir[d.decision_id] = c
    keep = {d: r for d, r in decs.items() if Q.get(d) and r.medoid_index in Q[d]}
    return keep, Q, cdir


def concordance(score: np.ndarray, q: np.ndarray) -> float:
    """Fraction of pairs with q_j != q_k ordered the same way by score (ties in score = 0.5). nan if no such pair."""

    num, den = 0.0, 0
    for a in range(len(q)):
        for b in range(a + 1, len(q)):
            if q[a] == q[b]:
                continue
            den += 1
            s = np.sign(score[a] - score[b]) * np.sign(q[a] - q[b])
            num += 1.0 if s > 0 else (0.5 if s == 0 else 0.0)
    return num / den if den else float("nan")


def cluster_ci(values: Sequence[float], clusters: Sequence[str], n_boot: int, seed: int):
    v = np.asarray(values, float)
    ok = np.isfinite(v)
    v, cl = v[ok], np.asarray(clusters)[ok]
    if v.size == 0:
        return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0, "episodes": 0}
    uniq = np.unique(cl)
    groups = [v[cl == c] for c in uniq]
    rng = np.random.default_rng(seed)
    stats = [
        np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]).mean() for _ in range(n_boot)
    ]
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return {"mean": float(v.mean()), "lo": float(lo), "hi": float(hi), "n": int(v.size), "episodes": int(len(uniq))}
