#!/usr/bin/env python3
"""S18 (post hoc, 19/12/2026): task dependence of the VLABench pi0.5 calibration and its prospective test.

A pre-submission review asked for (i) the prospective test on all ten tasks next to the nine, (ii) a leave-one-task-
out check, and (iii) task-weighted (macro) against episode-weighted averages. The seven fitted and six prospective arms
are those of Table 2 and analysis/prediction_baselines.py (S17).

Held-out R_rel is recomputed per probe episode with the frozen estimators, then averaged over the episodes of the tasks
kept: medoid_risk.decision_risks (Single, Reject, Medoid N = 5/10/20, cold50), coupling_check.cold_risks with the twin
removed (cold50/25/75 medoids; cold75 single sample from the M1 probe), and the medoid under lambda_rot = 0, 0.01, 0.2
as in metric_sensitivity.py. The nine-task pooled values are checked against the published JSON files.
Success is the rollout outcome of each arm (results/experiments.json). The unit of every fit is the arm.

  python analysis/task_holdout.py  ->  results/vlabench/cluster/task_holdout.json
"""

from __future__ import annotations

import glob
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VC = ROOT / "results" / "vlabench" / "cluster"
D3 = ROOT / "data" / "cluster" / "vlabench" / "d3_probe"
MP = ROOT / "data" / "cluster" / "vlabench" / "m_probe"
OUT = VC / "task_holdout.json"
FITTED = {
    "sample0": "vclu:sample0_h8",
    "rejrand": "vclu:rejrand_h8",
    "medoid_5": "vclu:medoidn5_h8",
    "cold50": "vclu:cold50_h8",
    "medoid_10": "vclu:medoidn10_h8",
    "medoid_20": "vclu:medoid_h8",
    "cold50medoid": "vclu:cold50medoid_h8",
}
PROSPECTIVE = {
    "cold25medoid": "vclu:cold25medoid_h8",
    "cold75medoid": "vclu:cold75medoid_h8",
    "cold75": "vclu:cold75_h8",
    "w1_lambda0": "vclu:medoidw0_h8",
    "w1_lambda0.01": "vclu:medoidw10_h8",
    "w1_lambda0.20": "vclu:medoidw200_h8",
}
LAMBDA_ARMS = {"w1_lambda0": 0.0, "w1_lambda0.01": 0.01, "w1_lambda0.20": 0.2}
TOY = "select_toy"


def arm_points(risk_rows, success, arms, tasks, weight: str = "episode") -> dict:
    """arm -> (R_rel, success %) over the given tasks. risk_rows: [(task, {arm: episode-mean R_rel})]; success:
    arm -> {(track, task, ep): 0/1}. weight 'episode' pools episodes; 'task' averages the per-task means."""
    out = {}
    for a in arms:
        r_by = {}
        for t, d in risk_rows:
            if t in tasks and a in d:
                r_by.setdefault(t, []).append(d[a])
        s_by = {}
        for k, v in success[a].items():
            if k[1] in tasks:
                s_by.setdefault(k[1], []).append(v)
        if weight == "task":
            r = float(np.mean([np.mean(v) for v in r_by.values()]))
            s = 100 * float(np.mean([np.mean(v) for v in s_by.values()]))
        else:
            r = float(np.mean([x for v in r_by.values() for x in v]))
            s = 100 * float(np.mean([x for v in s_by.values() for x in v]))
        out[a] = (r, s)
    return out


def canonical_success(success: dict, alias: dict) -> dict:
    """Merge track-specific task names (e.g. T3's select_nth_largest_poker) into the canonical task, as the probes do."""
    return {a: {(k[0], alias.get(k[1], k[1]), *k[2:]): v for k, v in d.items()} for a, d in success.items()}


def errors_from_line(slope: float, intercept: float, pts: dict) -> dict:
    """errors = observed - (intercept + slope * R) for arm -> (R, success %)."""
    e = {a: s - (intercept + slope * r) for a, (r, s) in pts.items()}
    v = np.abs(np.array(list(e.values())))
    return {"errors": e, "mae": float(v.mean()), "max_abs": float(v.max())}


def score(fitted: dict, new: dict) -> dict:
    """OLS line on the fitted arms' (R, S); errors = observed - predicted on the new arms."""
    x, y = np.array(list(fitted.values()), float).T
    slope, intercept = (float(v) for v in np.polyfit(x, y, 1))
    return {
        "slope": slope,
        "intercept": intercept,
        "r": float(np.corrcoef(x, y)[0, 1]),
        **errors_from_line(slope, intercept, new),
    }


def leave_one_task_out(risk_rows, success, fitted_arms, new_arms, tasks, weight: str = "episode") -> dict:
    out = {}
    for t in sorted(tasks):
        keep = set(tasks) - {t}
        pts = arm_points(risk_rows, success, list(fitted_arms) + list(new_arms), keep, weight)
        out[t] = score({a: pts[a] for a in fitted_arms}, {a: pts[a] for a in new_arms})
    return out


def episode_risks() -> list:
    """[(task, {arm: mean R_rel over the episode's probe decisions})] for every D3 probe episode."""
    sys.path.insert(0, str(ROOT / "analysis"))
    sys.path.insert(0, str(ROOT / "flowbased_aac"))
    import coupling_check as cc
    import medoid_risk as mr
    from flowbased_aac.ccs import _pose_distance

    def lam_pick(S, lam):
        pre = np.asarray(S, float)[:, :8]
        return int(np.argmin(_pose_distance(pre[:, None], pre[None], lam, "euler").sum(axis=1)))

    rows = []
    for f in sorted(glob.glob(str(D3 / "*.npz"))):
        w = np.load(f)
        task = mr.ALIAS_BACK.get(str(w["task"]), str(w["task"]))
        mf = MP / Path(f).name
        z = np.load(mf) if mf.exists() else None
        dec = []
        for j in range(len(w["decisions"])):
            warm, stored = w["warm"][j], w["stored_samples"][j]
            d = mr.decision_risks(warm, stored, w["cold0"][j], w["cold50"][j])
            r = {a: d[a] for a in ("sample0", "rejrand", "medoid_5", "medoid_10", "medoid_20", "cold50")}
            r["cold50medoid"] = cc.cold_risks(warm, stored, w["cold50"][j])["medoid_decoupled"]
            if z is not None:
                r["cold25medoid"] = cc.cold_risks(warm, stored, z["cold25"][j])["medoid_decoupled"]
                c75 = cc.cold_risks(warm, stored, z["cold75"][j])
                r["cold75medoid"], r["cold75"] = c75["medoid_decoupled"], c75["single"]
            pool, ref = np.concatenate([stored, warm[:10]]), warm[10:]
            base = float(np.mean([mr.dist(p, ref).mean() for p in pool]))
            S = pool[:20]
            for arm, lam in LAMBDA_ARMS.items():
                r[arm] = float(mr.dist(S[lam_pick(S, lam)], ref).mean()) / base
            dec.append(r)
        rows.append((task, {k: float(np.mean([x[k] for x in dec])) for k in dec[0]}))
    return rows


def published_check(rows) -> float:
    """Largest |difference| between the recomputed nine-task pooled R_rel and the published estimates."""
    mr_ = json.loads((VC / "medoid_risk.json").read_text())["groups"]["other9"]
    cc_ = json.loads((VC / "coupling_check.json").read_text())["groups"]["other9"]
    ms_ = json.loads((VC / "metric_sensitivity.json").read_text())["groups"]["other9"]
    ref = {a: mr_[a][0] for a in ("sample0", "rejrand", "medoid_5", "medoid_10", "medoid_20", "cold50")}
    ref.update(
        {
            "cold50medoid": cc_["cold50_d3:medoid_decoupled"][0],
            "cold25medoid": cc_["cold25:medoid_decoupled"][0],
            "cold75medoid": cc_["cold75:medoid_decoupled"][0],
            "cold75": cc_["cold75:single"][0],
            "w1_lambda0": ms_["lambda_0.0"]["R_rel"],
            "w1_lambda0.01": ms_["lambda_0.01"]["R_rel"],
            "w1_lambda0.20": ms_["lambda_0.2"]["R_rel"],
        }
    )
    mine = {a: float(np.mean([d[a] for t, d in rows if t != TOY and a in d])) for a in ref}
    return max(abs(mine[a] - ref[a]) for a in ref)


def main() -> int:
    sys.path.insert(0, str(ROOT / "analysis"))
    import build_readme as br

    rows = episode_risks()
    gap = published_check(rows)
    assert gap < 6e-4, f"recomputed R_rel differs from the published estimates by {gap}"
    data = br.Data(json.loads((ROOT / "results" / "experiments.json").read_text()))
    arms = {**FITTED, **PROSPECTIVE}
    succ = {a: data.get(arm) for a, arm in arms.items()}
    import medoid_risk as mr

    succ = canonical_success(succ, mr.ALIAS_BACK)
    common = set.intersection(*[set(v) for v in succ.values()])
    succ = {a: {k: v for k, v in d.items() if k in common} for a, d in succ.items()}
    all_tasks = {k[1] for k in common}
    nine = all_tasks - {TOY}

    def block(tasks, weight="episode"):
        pts = arm_points(rows, succ, arms, tasks, weight)
        sc = score({a: pts[a] for a in FITTED}, {a: pts[a] for a in PROSPECTIVE})
        return {
            "points": {a: [round(p[0], 4), round(p[1], 2)] for a, p in pts.items()},
            **{
                k: (round(v, 3) if isinstance(v, float) else {a: round(x, 2) for a, x in v.items()})
                for k, v in sc.items()
            },
        }

    loto = leave_one_task_out(rows, succ, FITTED, PROSPECTIVE, nine)
    toy_pts = arm_points(rows, succ, arms, {TOY})
    pts9 = arm_points(rows, succ, arms, nine)
    nine_sc = score({x: pts9[x] for x in FITTED}, {x: pts9[x] for x in PROSPECTIVE})
    res = {
        "note": "post hoc (S18, 19/12/2026); unit of fit = arm; errors = observed - predicted (pts)",
        "published_R_rel_max_abs_gap": round(gap, 6),
        "episodes": {t: sum(1 for k in common if k[1] == t) for t in sorted(all_tasks)},
        "nine_tasks_episode_weighted": block(nine),
        "nine_tasks_task_weighted": block(nine, "task"),
        "ten_tasks_episode_weighted": block(all_tasks),
        "select_toy_alone": {a: [round(p[0], 4), round(p[1], 2)] for a, p in toy_pts.items()},
        "select_toy_scored_by_nine_task_line": {
            k: (round(v, 2) if isinstance(v, float) else {x: round(y, 2) for x, y in v.items()})
            for k, v in errors_from_line(
                nine_sc["slope"], nine_sc["intercept"], {x: toy_pts[x] for x in PROSPECTIVE}
            ).items()
        },
        "leave_one_task_out": {
            t: {
                "slope": round(v["slope"], 2),
                "intercept": round(v["intercept"], 2),
                "mae": round(v["mae"], 2),
                "max_abs": round(v["max_abs"], 2),
                "errors": {a: round(x, 2) for a, x in v["errors"].items()},
            }
            for t, v in loto.items()
        },
        "leave_one_task_out_range": {
            "slope": [
                round(min(v["slope"] for v in loto.values()), 2),
                round(max(v["slope"] for v in loto.values()), 2),
            ],
            "mae": [round(min(v["mae"] for v in loto.values()), 2), round(max(v["mae"] for v in loto.values()), 2)],
            "max_abs": round(max(v["max_abs"] for v in loto.values()), 2),
            "all_errors_within_3": all(v["max_abs"] <= 3.0 for v in loto.values()),
        },
    }
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k not in ("leave_one_task_out",)}, indent=1)[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
