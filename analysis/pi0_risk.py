#!/usr/bin/env python3
"""P1 (docs/PLAN_2026-12-07.md section 2; results/experiments.json, P1): does the MBR risk law of pi0.5 carry over to the
pi0 checkpoint on the same VLABench states?

Per decision of the P1 probe (tools/cluster/pprobe_query.py: 40 warm, 20 cold50, 20 cold75 pi0 samples at the D3/M1
restored C0 states, every sampler with its own seed), with the construction of analysis/medoid_risk.py:
    pool = warm[0:30], reference = warm[30:40], R(x) = mean_ref d(x, r), R_rel = R / mean_pool R(p)
    selectors: sample0 = pool[0], medoid_20 = medoid of pool[0:20], cold50 = cold50[0], cold50medoid, cold75, cold75medoid
    base_m = mean_pool R(p) in metres (typical warm risk of the checkpoint)

Registered rule (written before the probe ran): the law's slope b = -42.38 (M1) predicts the 9-task success difference
of each X1 arm against vpi0:sample0_h8 as
    H-rel:  b * (R_rel[arm] - R_rel[sample0])
    H-abs:  b * k * (R_rel[arm] - R_rel[sample0]),  k = base_m(pi0) / base_m(pi0.5) on the same states (D3 probe)
for arm in medoid_20 (vpi0:medoid_h8), cold50 (vpi0:cold50_h8), cold50medoid (vpi0:cold50medoid_h8). The winner is the
hypothesis with the smaller sum of squared errors; it "fits" only if its largest error is <= 2.5 points. X1's success
rates were already known, so this is an out-of-sample test with frozen coefficients, not a prediction.

  python analysis/pi0_risk.py [--pprobe data/cluster/vlabench/p_probe]  ->  results/vlabench/cluster/P1_pi0_risk.json
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import medoid_risk as mr  # noqa: E402  (frozen; imported, not modified)

ARMS = {"medoid_20": "vpi0:medoid_h8", "cold50": "vpi0:cold50_h8", "cold50medoid": "vpi0:cold50medoid_h8"}
FIT_MAX_ERR = 2.5


def decision_risks(warm, cold50, cold75) -> dict:
    pool, ref = warm[:30], warm[30:40]
    R = lambda x: float(mr.dist(x, ref).mean())
    base = float(np.mean([R(p) for p in pool]))
    out = {"sample0": R(pool[0]), "medoid_20": R(pool[mr.medoid(pool[:20])])}
    for name, S in (("cold50", cold50), ("cold75", cold75)):
        out[name] = R(S[0]); out[f"{name}medoid"] = R(S[mr.medoid(S)])
    out = {k: v / base for k, v in out.items()}
    out["base_m"] = base
    return out


def pi05_base(warm, stored) -> float:
    """Typical warm risk (m) of pi0.5 at a D3 decision, with medoid_risk.py's pool and reference."""
    pool, ref = np.concatenate([stored, warm[:10]]), warm[10:]
    return float(np.mean([mr.dist(p, ref).mean() for p in pool]))


def transfer_rule(rel: dict, slope: float, k_abs: float, observed: dict) -> dict:
    preds = {"H-rel": {a: slope * (rel[a] - rel["sample0"]) for a in observed},
             "H-abs": {a: slope * k_abs * (rel[a] - rel["sample0"]) for a in observed}}
    sse = {h: sum((p[a] - observed[a]) ** 2 for a in observed) for h, p in preds.items()}
    winner = min(sse, key=sse.get)
    max_err = max(abs(preds[winner][a] - observed[a]) for a in observed)
    return {"predictions": {h: {a: round(v, 2) for a, v in p.items()} for h, p in preds.items()},
            "sse": {h: round(v, 3) for h, v in sse.items()}, "winner": winner, "max_err": round(max_err, 2),
            "fits": bool(max_err <= FIT_MAX_ERR)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pprobe", default=str(ROOT / "data" / "cluster" / "vlabench" / "p_probe"))
    ap.add_argument("--probe", default=str(ROOT / "data" / "cluster" / "vlabench" / "d3_probe"))
    ap.add_argument("--out", default=str(ROOT / "results" / "vlabench" / "cluster" / "P1_pi0_risk.json"))
    args = ap.parse_args()
    import build_readme as br

    reg = json.loads((ROOT / "results" / "experiments.json").read_text())
    slope = next(e for e in reg["experiments"] if e["id"] == "M1")["law"]["slope"]
    groups: dict = {"select_toy": {}, "other9": {}}
    b0, b5, n_dec = [], [], 0
    for f in sorted(glob.glob(str(Path(args.pprobe) / "*.npz"))):
        d3 = Path(args.probe) / Path(f).name
        if not d3.exists():
            continue
        z, w = np.load(f), np.load(d3)
        assert np.array_equal(z["decisions"], w["decisions"]), f
        task = mr.ALIAS_BACK.get(str(z["task"]), str(z["task"]))
        g = "select_toy" if task == "select_toy" else "other9"
        ep = [decision_risks(z["warm"][j], z["cold50"][j], z["cold75"][j]) for j in range(len(z["decisions"]))]
        n_dec += len(ep)
        for k in ep[0]:
            groups[g].setdefault(k, []).append(float(np.mean([e[k] for e in ep])))
        if g == "other9":
            b0.append(float(np.mean([e["base_m"] for e in ep])))
            b5.append(float(np.mean([pi05_base(w["warm"][j], w["stored_samples"][j]) for j in range(len(ep))])))
    rng = np.random.default_rng(0)
    res = {"decisions": n_dec, "groups": {g: {k: mr.boot_ci(v, rng) for k, v in d.items()} for g, d in groups.items()}}
    k_abs = float(np.mean(b0) / np.mean(b5))
    data = br.Data(reg)
    observed = {}
    for a, arm in ARMS.items():
        c = br.compare(data, arm, "vpi0:sample0_h8", {"exclude_tasks": ["select_toy"]})
        observed[a] = round(c["diff"], 2)
    rel = {k: v[0] for k, v in res["groups"]["other9"].items()}
    res.update({"slope": slope, "k_abs": round(k_abs, 4), "base_m_pi0": float(np.mean(b0)), "base_m_pi05": float(np.mean(b5)),
                "observed_other9": observed, "rule": transfer_rule(rel, slope, k_abs, observed)})
    print(f"{n_dec} decisions; k_abs {k_abs:.3f} (pi0 {np.mean(b0) * 1000:.1f} mm / pi0.5 {np.mean(b5) * 1000:.1f} mm)")
    print("R_rel other9:", {k: round(v, 3) for k, v in rel.items()})
    print("rule:", res["rule"])
    Path(args.out).write_text(json.dumps(res, indent=1) + "\n")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
