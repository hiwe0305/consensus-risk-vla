#!/usr/bin/env python3
"""S11 (post hoc, results/experiments.json): two checks of risk-only prediction on VLABench (pi0.5, nine tasks).

(a) Secant slopes. Between consecutive operating points (medoid -> sample0 -> rank17 -> rank18) the slope
    b = dS / dR, with R_rel of every arm measured at the SAME probe (the K1 probe) and S from the 2 210 episode pairs
    common to all arms. R is bootstrapped over probe episodes and S over episode pairs stratified by track x task;
    the two sources are independent, so the draws are combined one to one. Reported: each slope, and the difference of
    the last and the first slope (flattening if its CI excludes 0).
(b) Matched risk. KeyStone and medoid of 5 (medoid of the first 5 samples of the probe's 20-sample pool, the same
    distribution as the medoidn5_h8 arm) at the same probe: dR and dS with CIs. If dR <= 0 and dS < 0, no
    non-increasing function of R predicts both arms: its error on one of them is at least |dS| / 2.

  python analysis/matched_risk.py  ->  results/vlabench/cluster/matched_risk.json
"""

from __future__ import annotations

import csv
import glob
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "flowbased_aac"))
KPROBE = ROOT / "data" / "cluster" / "vlabench" / "k_probe"
OUT = ROOT / "results" / "vlabench" / "cluster" / "matched_risk.json"
ARMS = ("medoid", "sample0", "rank17", "rank18", "keystone", "medoidn5")
CHAIN = ("medoid", "sample0", "rank17", "rank18")
N_BOOT = 4000


def ci(x: np.ndarray) -> list[float]:
    return [round(float(np.percentile(x, 2.5)), 2), round(float(np.percentile(x, 97.5)), 2)]


def secants(R: dict, S: dict, Rb: dict, Sb: dict, chain=CHAIN) -> dict:
    """Point slope and bootstrap draws for each consecutive pair of the chain (R in units, S in percent)."""
    out = {}
    for a, b in zip(chain, chain[1:]):
        out[f"{a}->{b}"] = {
            "dR": round(R[b] - R[a], 4),
            "slope": round((S[b] - S[a]) / (R[b] - R[a]), 2),
            "draws": (Sb[b] - Sb[a]) / (Rb[b] - Rb[a]),
        }
    return out


def monotone_error_bound(dR: float, dS: float) -> float:
    """Least worst-case error of any non-increasing predictor of S from R, for two arms with dR <= 0 and dS < 0."""
    return abs(dS) / 2 if dR <= 0 and dS < 0 else 0.0


def probe_R() -> tuple[list[str], dict]:
    import medoid_risk as mr
    from flowbased_aac.ccs import select_keystone
    from flowbased_aac.rank_select import consensus_order

    rows = []
    for f in sorted(glob.glob(str(KPROBE / "*.npz"))):
        if ".tmp." in f:
            continue
        z = np.load(f)
        if mr.ALIAS_BACK.get(str(z["task"]), str(z["task"])) == "select_toy":
            continue
        for j in range(len(z["decisions"])):
            P, Pn, ref = (np.asarray(z[k][j], float) for k in ("pool", "pool_norm", "ref"))
            base = float(np.mean([mr.dist(p, ref).mean() for p in P]))
            R = lambda x: float(mr.dist(x, ref).mean()) / base
            o = consensus_order(P, 8)
            rows.append(
                {
                    "ep": Path(f).stem,
                    "medoid": R(P[o[0]]),
                    "sample0": R(P[0]),
                    "rank17": R(P[o[17]]),
                    "rank18": R(P[o[18]]),
                    "medoidn5": R(P[consensus_order(P[:5], 8)[0]]),
                    "keystone": R(P[select_keystone(Pn)["index"]]),
                }
            )
    eps = sorted({r["ep"] for r in rows})
    return eps, {k: np.array([np.mean([r[k] for r in rows if r["ep"] == e]) for e in eps]) for k in ARMS}


def success() -> tuple[list, dict]:
    S = {}
    for a in ARMS:
        o = {}
        for f in glob.glob(str(ROOT / f"results/vlabench/cluster/T*/{a}_h8/*/episodes.csv")):
            tr = Path(f).parts[-4]
            for r in csv.DictReader(open(f)):
                if r["task"] != "select_toy":
                    o[(tr, r["task"], r["episode"])] = int(r["success"])
        S[a] = o
    keys = sorted(set.intersection(*[set(v) for v in S.values()]))
    return keys, {a: np.array([S[a][k] for k in keys], float) for a in ARMS}


def main() -> int:
    if not glob.glob(str(KPROBE / "*.npz")):
        print(
            f"no probe files in {KPROBE.relative_to(ROOT)} (stored samples, not in the supplementary package); "
            f"{OUT.relative_to(ROOT)} left unchanged"
        )
        return 2
    rng = np.random.default_rng(1)
    eps, E = probe_R()
    keys, M = success()
    ib = rng.integers(0, len(eps), (N_BOOT, len(eps)))
    strata = {}
    for i, k in enumerate(keys):
        strata.setdefault(k[:2], []).append(i)
    strata = [np.array(v) for v in strata.values()]
    isb = np.stack([np.concatenate([v[rng.integers(0, len(v), len(v))] for v in strata]) for _ in range(N_BOOT)])
    R = {a: float(E[a].mean()) for a in ARMS}
    S = {a: float(100 * M[a].mean()) for a in ARMS}
    Rb = {a: E[a][ib].mean(1) for a in ARMS}
    Sb = {a: 100 * M[a][isb].mean(1) for a in ARMS}
    sec = secants(R, S, Rb, Sb)
    first, last = sec[f"{CHAIN[0]}->{CHAIN[1]}"], sec[f"{CHAIN[-2]}->{CHAIN[-1]}"]
    dR, dS = R["keystone"] - R["medoidn5"], S["keystone"] - S["medoidn5"]
    out = {
        "probe_episodes": len(eps),
        "pairs": len(keys),
        "R_rel_K1_probe": {a: round(R[a], 4) for a in ARMS},
        "success": {a: round(S[a], 2) for a in ARMS},
        "secants": {k: {"dR": v["dR"], "slope": v["slope"], "ci95": ci(v["draws"])} for k, v in sec.items()},
        "last_minus_first_slope": {
            "point": round(last["slope"] - first["slope"], 2),
            "ci95": ci(last["draws"] - first["draws"]),
        },
        "keystone_vs_medoidn5": {
            "dR": round(dR, 4),
            "dR_ci95": [round(float(np.percentile(Rb["keystone"] - Rb["medoidn5"], q)), 4) for q in (2.5, 97.5)],
            "dS": round(dS, 2),
            "dS_ci95": ci(Sb["keystone"] - Sb["medoidn5"]),
            "monotone_error_bound": round(monotone_error_bound(dR, dS), 2),
        },
    }
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
