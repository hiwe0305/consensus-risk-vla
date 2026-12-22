#!/usr/bin/env python3
"""S15 (post hoc, 19/12/2026): does the equal mean risk of KeyStone and the 5-sample Medoid hide per-task differences?

The article reports that KeyStone and the 5-sample pose Medoid have nearly the same held-out risk yet KeyStone
succeeds about 3 points less often (Section RQ3(b)). A pre-submission review asked for the paired risk difference and
its distribution per task. All selectors are scored here on the same K1 probe (the ~2,500 restored medoid_h8
decisions; a pool of 20 pi0.5 samples in pose and normalised action space, seed 0, and 20 held-out references, seed 1):
  medoid_20  rank_select.consensus_order(pool, 8)[0]      (medoid_h8)
  medoid_5   medoid_risk.medoid(pool[:5])                   (medoidn5_h8: the first five samples form the pool)
  keystone   ccs.select_keystone(pool_norm)                 (keystone_h8; 'clustered' = its two-means branch fired)
  nmedoid    rank_select.select_nmedoid(pool_norm)          (nmedoid_h8: KeyStone's metric without clustering)
R_rel = mean distance to the references / mean over the pool (medoid_risk.dist), averaged within an episode, then over
episodes. Success: paired rollouts of the four arms (results/experiments.json, track aliases merged).
Predicted success differences use the calibration slope of Eq. (4), -43.36 points per unit R_rel.

  python analysis/equal_risk_tasks.py  ->  results/vlabench/cluster/equal_risk_tasks.json
"""

from __future__ import annotations

import glob
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
KPROBE = ROOT / "data" / "cluster" / "vlabench" / "k_probe"
OUT = ROOT / "results" / "vlabench" / "cluster" / "equal_risk_tasks.json"
SLOPE = -43.36
ARMS = {
    "medoid_20": "vclu:medoid_h8",
    "medoid_5": "vclu:medoidn5_h8",
    "keystone": "vclu:keystone_h8",
    "nmedoid": "vclu:nmedoid_h8",
}
TOY = "select_toy"
REPS = 2000


def episode_means(rows: list, keys: list) -> dict:
    """task -> episode -> {key: mean over that episode's decisions}."""
    acc: dict = {}
    for r in rows:
        ep = acc.setdefault(r["task"], {}).setdefault(r["ep"], {k: [] for k in keys})
        for k in keys:
            ep[k].append(r[k])
    return {t: {e: {k: float(np.mean(v)) for k, v in d.items()} for e, d in eps.items()} for t, eps in acc.items()}


def pooled_episodes(em: dict, tasks) -> list:
    """Episode means of the given tasks in a fixed (sorted) order, so bootstrap draws do not depend on set ordering."""
    return [em[t][e] for t in sorted(tasks) for e in sorted(em[t])]


def paired_diff(a: dict, b: dict, rng, reps: int = REPS) -> tuple:
    """Success of a minus b in points over their common episodes, with a 95% bootstrap interval over episodes."""
    keys = sorted(set(a) & set(b))
    d = np.array([a[k] - b[k] for k in keys], float)
    boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(reps)]
    return 100 * float(d.mean()), 100 * float(np.percentile(boot, 2.5)), 100 * float(np.percentile(boot, 97.5))


def _mean_ci(v, rng, reps: int = REPS) -> list:
    v = np.asarray(v, float)
    boot = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(reps)]
    return [
        round(float(v.mean()), 4),
        round(float(np.percentile(boot, 2.5)), 4),
        round(float(np.percentile(boot, 97.5)), 4),
    ]


def probe_rows() -> list:
    sys.path.insert(0, str(ROOT / "analysis"))
    sys.path.insert(0, str(ROOT / "flowbased_aac"))
    import medoid_risk as mr
    from flowbased_aac.ccs import select_keystone
    from flowbased_aac.rank_select import consensus_order, select_nmedoid

    rows = []
    for f in sorted(glob.glob(str(KPROBE / "*.npz"))):
        if ".tmp." in f:
            continue
        z = np.load(f)
        task = mr.ALIAS_BACK.get(str(z["task"]), str(z["task"]))
        for j in range(len(z["decisions"])):
            P, Pn, ref = (np.asarray(z[k][j], float) for k in ("pool", "pool_norm", "ref"))
            base = float(np.mean([mr.dist(p, ref).mean() for p in P]))
            R = lambda i: float(mr.dist(P[i], ref).mean()) / base  # noqa: E731
            ks = select_keystone(Pn)
            rows.append(
                {
                    "task": task,
                    "ep": Path(f).stem,
                    "decision": int(j),
                    "medoid_20": R(int(consensus_order(P, 8)[0])),
                    "medoid_5": R(mr.medoid(P[:5])),
                    "keystone": R(int(ks["index"])),
                    "nmedoid": R(int(select_nmedoid(Pn)["index"])),
                    "clustered": float(bool(ks["ks_clustered"])),
                }
            )
    return rows


def main() -> int:
    sys.path.insert(0, str(ROOT / "analysis"))
    import build_readme as br
    import medoid_risk as mr

    rng = np.random.default_rng(0)
    rows = probe_rows()
    data = br.Data(json.loads((ROOT / "results" / "experiments.json").read_text()))
    succ = {}
    for a, arm in ARMS.items():
        succ[a] = {(k[0], mr.ALIAS_BACK.get(k[1], k[1]), *k[2:]): v for k, v in data.get(arm).items()}
    keys = list(ARMS) + ["clustered"]
    em = episode_means(rows, keys)

    def summarise(tasks):
        eps = pooled_episodes(em, tasks)
        dec = [r for r in rows if r["task"] in tasks]
        dr = np.array([r["keystone"] - r["medoid_5"] for r in dec])
        cl = np.array([r["clustered"] for r in dec], bool)
        s = {a: {k: v for k, v in succ[a].items() if k[1] in tasks} for a in ARMS}
        out = {
            "episodes_probe": len(eps),
            "decisions": len(dec),
            "R_rel": {a: _mean_ci([e[a] for e in eps], rng) for a in ARMS},
            "dR_keystone_minus_medoid5": _mean_ci([e["keystone"] - e["medoid_5"] for e in eps], rng),
            "dR_nmedoid_minus_medoid5": _mean_ci([e["nmedoid"] - e["medoid_5"] for e in eps], rng),
            "dR_decision_quantiles": {f"p{q}": round(float(np.percentile(dr, q)), 4) for q in (10, 25, 50, 75, 90)},
            "share_keystone_riskier": round(float((dr > 0).mean()), 3),
            "share_clustered": round(float(cl.mean()), 3),
            "dR_when_clustered": round(float(dr[cl].mean()), 4) if cl.any() else None,
            "dR_when_unimodal": round(float(dr[~cl].mean()), 4) if (~cl).any() else None,
            "success": {a: round(100 * float(np.mean(list(v.values()))), 2) for a, v in s.items()},
            "dS_keystone_minus_medoid5": [round(x, 2) for x in paired_diff(s["keystone"], s["medoid_5"], rng)],
            "dS_nmedoid_minus_medoid5": [round(x, 2) for x in paired_diff(s["nmedoid"], s["medoid_5"], rng)],
        }
        out["dS_keystone_predicted"] = round(SLOPE * out["dR_keystone_minus_medoid5"][0], 2)
        return out

    nine = sorted(t for t in em if t != TOY)
    per_task = {t: summarise({t}) for t in nine}
    res = {
        "note": "post hoc (S15, 19/12/2026); K1 probe; dR = R_rel(keystone) - R_rel(medoid_5), dS in points",
        "nine_tasks": summarise(set(nine)),
        "per_task": per_task,
        "tasks_dR_ci_above_0": [t for t, v in per_task.items() if v["dR_keystone_minus_medoid5"][1] > 0],
        "tasks_dR_ci_below_0": [t for t, v in per_task.items() if v["dR_keystone_minus_medoid5"][2] < 0],
        "corr_task_dR_dS": round(
            float(
                np.corrcoef(
                    [v["dR_keystone_minus_medoid5"][0] for v in per_task.values()],
                    [v["dS_keystone_minus_medoid5"][0] for v in per_task.values()],
                )[0, 1]
            ),
            3,
        ),
    }
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res["nine_tasks"], indent=1))
    for t, v in per_task.items():
        print(
            f"{t:22s} dR {v['dR_keystone_minus_medoid5']}  dS {v['dS_keystone_minus_medoid5']}  pred {v['dS_keystone_predicted']}"
            f"  clustered {v['share_clustered']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
