#!/usr/bin/env python3
"""Noise-coupling check of the held-out risk of the cold medoid arms (found 07/12 while writing the P1 probe).

The cold samplers (vlabench/cold.py, seed 0) draw their initial noise from the same key stream as the warm sampler of
the D3 probe (seed 0, one call per decision, same order), so cold_s[k] = flow(s * eps_k) is the shrunk twin of
warm[k] = flow(eps_k). analysis/medoid_risk.py uses warm[10:20] as the held-out reference, so a cold medoid whose index
j lies in 10..19 is scored against its own twin: its risk is biased low. One cold sample (index 0, twin in the pool) and
every warm selector are not affected.

This script recomputes the cold selectors' R_rel with the twin removed from the reference (R over the 9 uncoupled
reference samples when j is in 10..19; unchanged otherwise), next to the original estimator, and reprojects the law's
predictions. medoid_risk.py (frozen, sha1 11e432ad8a) is imported, not modified.

  python analysis/coupling_check.py  ->  results/vlabench/cluster/coupling_check.json
"""

from __future__ import annotations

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
OUT = ROOT / "results" / "vlabench" / "cluster" / "coupling_check.json"


def twin_ratio(S: np.ndarray, W: np.ndarray) -> float:
    """mean d(S[k], W[k]) / mean d(S[k], W[k']) over k' != k (1 = no coupling)."""
    same, other = [], []
    for k in range(min(len(S), len(W))):
        d = mr.dist(S[k], W[: len(S)])
        same.append(d[k])
        other.append(np.delete(d, k).mean())
    return float(np.mean(same) / np.mean(other))


def cold_risks(warm, stored, S) -> dict:
    """R_rel of the medoid of S and of S[0]: the original estimator (reference warm[10:20]) and the decoupled one (the
    twin warm[j] dropped from the reference when the selected index j is in 10..19)."""
    pool = np.concatenate([stored, warm[:10]])
    ref = warm[10:]
    base = float(np.mean([mr.dist(p, ref).mean() for p in pool]))
    j = mr.medoid(S)
    d = mr.dist(S[j], ref)
    dec = np.delete(d, j - 10).mean() if j >= 10 else d.mean()
    return {
        "medoid": float(d.mean()) / base,
        "medoid_decoupled": float(dec) / base,
        "medoid_in_ref_half": float(j >= 10),
        "single": float(mr.dist(S[0], ref).mean()) / base,
    }


def main() -> int:
    reg = json.loads((ROOT / "results" / "experiments.json").read_text())
    m1 = next(e for e in reg["experiments"] if e["id"] == "M1")
    a, b = m1["law"]["intercept"], m1["law"]["slope"]
    groups: dict = {"other9": {}, "select_toy": {}}
    ratios = {}
    for f in sorted(glob.glob(str(D3 / "*.npz"))):
        w = np.load(f)
        task = mr.ALIAS_BACK.get(str(w["task"]), str(w["task"]))
        g = "select_toy" if task == "select_toy" else "other9"
        sets = {"cold50_d3": w["cold50"]}
        mf = MP / Path(f).name
        if mf.exists():
            z = np.load(mf)
            assert np.array_equal(z["decisions"], w["decisions"]), f
            sets.update({k: z[k] for k in ("cold25", "cold50", "cold75")})
        for name, S in sets.items():
            ep = [cold_risks(w["warm"][i], w["stored_samples"][i], S[i]) for i in range(len(w["decisions"]))]
            for key in ep[0]:
                groups[g].setdefault(f"{name}:{key}", []).append(float(np.mean([e[key] for e in ep])))
            if len(ratios.get(name, [])) < 3000:
                ratios.setdefault(name, []).extend(twin_ratio(S[i], w["warm"][i]) for i in range(len(w["decisions"])))
    rng = np.random.default_rng(0)
    res = {
        "twin_distance_ratio": {k: float(np.mean(v)) for k, v in ratios.items()},
        "groups": {g: {k: mr.boot_ci(v, rng) for k, v in d.items()} for g, d in groups.items()},
        "law": {"intercept": a, "slope": b},
    }
    o = res["groups"]["other9"]
    res["law_other9"] = {}
    for s in ("cold25", "cold50", "cold75", "cold50_d3"):
        if f"{s}:medoid" in o:
            r0, r1 = o[f"{s}:medoid"][0], o[f"{s}:medoid_decoupled"][0]
            res["law_other9"][f"{s}medoid"] = {
                "R_rel": round(r0, 4),
                "R_rel_decoupled": round(r1, 4),
                "law": round(a + b * r0, 2),
                "law_decoupled": round(a + b * r1, 2),
            }
    # post hoc refit of the 7-arm law (MEDOID_THEORY section 3) with the decoupled cold50medoid risk; the warm arms and
    # the single cold50 sample are unaffected by the coupling, so their (R_rel, success) points are kept as published
    fit_arms = {
        "sample0": (1.017, 25.3),
        "rejrand": (0.895, 30.8),
        "medoid_5": (0.801, 33.5),
        "cold50": (0.779, 36.0),
        "medoid_10": (0.755, 35.8),
        "medoid_20": (0.732, 36.4),
    }
    observed_m1 = {"cold25medoid": 38.2, "cold75medoid": 39.5, "cold75": 31.0}
    res["refit"] = {}
    for lab, c50 in (("published", o["cold50_d3:medoid"][0]), ("decoupled", o["cold50_d3:medoid_decoupled"][0])):
        pts = {**fit_arms, "cold50medoid": (c50, 40.1)}
        x = np.array([v[0] for v in pts.values()])
        y = np.array([v[1] for v in pts.values()])
        sl, ic = np.polyfit(x, y, 1)
        rm1 = {
            "cold25medoid": o[f"cold25:medoid{'' if lab == 'published' else '_decoupled'}"][0],
            "cold75medoid": o[f"cold75:medoid{'' if lab == 'published' else '_decoupled'}"][0],
            "cold75": 0.854,
        }
        res["refit"][lab] = {
            "intercept": round(float(ic), 2),
            "slope": round(float(sl), 2),
            "r": round(float(np.corrcoef(x, y)[0, 1]), 3),
            "max_abs_err": round(float(np.abs(y - (ic + sl * x)).max()), 2),
            "m1_errors": {k: round(observed_m1[k] - (ic + sl * v), 2) for k, v in rm1.items()},
        }
        print(f"refit ({lab}): {res['refit'][lab]}")
    print("twin distance ratio (1 = no coupling):", {k: round(v, 3) for k, v in res["twin_distance_ratio"].items()})
    for k, v in res["law_other9"].items():
        print(
            f"{k}: R_rel {v['R_rel']:.4f} -> decoupled {v['R_rel_decoupled']:.4f}; law {v['law']} -> {v['law_decoupled']}"
        )
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
