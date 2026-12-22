#!/usr/bin/env python3
"""How far off are the held-out risks R_rel of the paper? Two offline checks on the D3 and M1 probes (post hoc, 2026-12-11).

1. Cold medoids. coupling_check.py drops the noise twin of the selected cold sample from the reference. The twin of a
   medoid is more central than a random sample, so dropping it, from the numerator alone or from the base as well, is
   itself a selection. Here the medoid is taken among one half of the cold samples and scored on the warm half that holds
   none of their twins (clean), next to: original (twin kept), twin_dropped (the paper's estimator), twin_dropped_both.
   The medoid has 10 candidates and its twin is always in the reference; in the paper this holds for about half of the
   decisions, so the paper's bias is about half of the one printed here.
2. Sample origin. Warm arms are selected among the samples stored during the episode, cold arms among samples drawn at the
   restored state, like the reference. Stored samples are more spread out. Arms that fit in half a pool are re-scored with
   warm samples only (pool warm[:10], reference warm[10:]).

  python analysis/risk_estimator_check.py  ->  results/vlabench/cluster/risk_estimator_check.json
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import glob
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import medoid_risk as mr  # noqa: E402

D3 = ROOT / "data" / "cluster" / "vlabench" / "d3_probe"
MP = ROOT / "data" / "cluster" / "vlabench" / "m_probe"
OUT = ROOT / "results" / "vlabench" / "cluster" / "risk_estimator_check.json"
HALVES = (np.arange(10), np.arange(10, 20))
SUCCESS = {"sample0": 25.3, "medoid_5": 33.5, "medoid_10": 35.8, "cold50": 36.0}  # 9 tasks, tab:fit


def pairwise(A, B):
    return np.array([mr.dist(a, B) for a in A])


def split_estimates(D, SS, TW, A, B) -> dict:
    """D: cold x warm, SS: cold x cold, TW: stored x warm distances. Cold sample k is the twin of warm sample k."""
    j = A[int(np.argmin(SS[np.ix_(A, A)].sum(axis=1)))]
    rest = A[A != j]
    return {
        "clean": D[j, B].mean() / TW[:, B].mean(),
        "original": D[j, A].mean() / TW[:, A].mean(),
        "twin_dropped": D[j, rest].mean() / TW[:, A].mean(),
        "twin_dropped_both": D[j, rest].mean() / TW[:, rest].mean(),
    }


def episode(f: str):
    w = np.load(f)
    if mr.ALIAS_BACK.get(str(w["task"]), str(w["task"])) == "select_toy":
        return None
    cold = {"cold50": w["cold50"]}
    if (MP / Path(f).name).exists():
        z = np.load(MP / Path(f).name)
        cold.update({k: z[k] for k in ("cold25", "cold75")})
    twin, origin = {}, []
    P, Q = HALVES
    for i in range(len(w["decisions"])):
        W, T = w["warm"][i], w["stored_samples"][i]
        WW, TT, TW = pairwise(W, W), pairwise(T, T), pairwise(T, W)
        for name, S in cold.items():
            D, SS = pairwise(S[i], W), pairwise(S[i], S[i])
            for A, B in ((P, Q), (Q, P)):
                for k, v in split_estimates(D, SS, TW, A, B).items():
                    twin.setdefault(f"{name}:{k}", []).append(v)
        paper, same = np.concatenate([TW[:, Q], WW[np.ix_(P, Q)]]).mean(), WW[np.ix_(P, Q)].mean()
        med = lambda X, n: int(np.argmin(X[:n, :n].sum(axis=1)))
        c = mr.dist(w["cold50"][i][0], W[Q]).mean()
        origin.append(
            {
                "spread_stored_over_warm": TT.sum() / WW.sum(),
                "sample0:paper": TW[0, Q].mean() / paper,
                "sample0:same": 1.0,
                "cold50:paper": c / paper,
                "cold50:same": c / same,
                **{f"medoid_{n}:paper": TW[med(TT, n), Q].mean() / paper for n in (5, 10)},
                **{f"medoid_{n}:same": WW[med(WW, n), Q].mean() / same for n in (5, 10)},
            }
        )
    return {k: float(np.mean(v)) for k, v in twin.items()}, {
        k: float(np.mean([o[k] for o in origin])) for k in origin[0]
    }


def main() -> int:
    with ProcessPoolExecutor(max_workers=12) as ex:
        eps = [e for e in ex.map(episode, sorted(glob.glob(str(D3 / "*.npz"))), chunksize=8) if e]
    rng = np.random.default_rng(0)
    ci = lambda v: [round(float(x), 4) for x in mr.boot_ci(v, rng)]
    res = {
        "note": "post hoc, offline, nine tasks; bootstrap over episodes",
        "episodes": len(eps),
        "twin": {},
        "origin": {},
    }
    for name in ("cold25", "cold50", "cold75"):
        col = {
            k: np.array([t[f"{name}:{k}"] for t, _ in eps if f"{name}:{k}" in t])
            for k in ("clean", "original", "twin_dropped", "twin_dropped_both")
        }
        res["twin"][name] = {
            "clean": ci(col["clean"]),
            **{f"{k}_minus_clean": ci(col[k] - col["clean"]) for k in col if k != "clean"},
        }
    for k in eps[0][1]:
        res["origin"][k] = ci([o[k] for _, o in eps])
    for kind in ("paper", "same"):
        x = np.array([res["origin"][f"{a}:{kind}"][0] for a in SUCCESS])
        y = np.array(list(SUCCESS.values()))
        res["origin"][f"slope_4arms:{kind}"] = round(float(np.polyfit(x, y, 1)[0]), 1)
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
