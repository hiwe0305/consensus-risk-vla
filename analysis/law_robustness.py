#!/usr/bin/env python3
"""S1 (post hoc, 08/12): how robust is the VLABench pi0.5 risk law?  Answers a reviewer's requests:

  1. CI of slope and intercept: paired episode bootstrap (stratified by track x task, all arms resampled together;
     R_rel of each arm drawn from its own bootstrap CI), and a task bootstrap (resample the nine tasks, per-task points
     of O2).
  2. Leave-one-arm-out: refit on six arms, predict the seventh.
  3. All ten tasks (select_toy back in, R_rel pooled over probe episodes).
  4. Robust fits: Theil-Sen and Huber.
  5. Within-task relation: task fixed effects (demeaned) with a task-cluster bootstrap, and a mixed model with random
     intercept and slope per task.
  6. Another normalisation: absolute held-out risk (mm) instead of R_rel.

Inputs: medoid_risk.json and coupling_check.json (R_rel; cold50medoid uses the twin-free 'medoid_decoupled'),
O2_task_slopes.json (per-task points), per-episode success (results/experiments.json via build_readme.Data), and the
D3 probe banks for the absolute risk. Frozen scripts are imported, not modified.

  python analysis/law_robustness.py  ->  results/vlabench/cluster/law_robustness.json
"""

from __future__ import annotations

import glob
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "flowbased_aac"))
OUT = ROOT / "results" / "vlabench" / "cluster" / "law_robustness.json"
VC = ROOT / "results" / "vlabench" / "cluster"
ARMS = {
    "sample0": "vclu:sample0_h8",
    "rejrand": "vclu:rejrand_h8",
    "medoid_5": "vclu:medoidn5_h8",
    "cold50": "vclu:cold50_h8",
    "medoid_10": "vclu:medoidn10_h8",
    "medoid_20": "vclu:medoid_h8",
    "cold50medoid": "vclu:cold50medoid_h8",
}


def fit(points: dict) -> dict:
    x = np.array([p[0] for p in points.values()], float)
    y = np.array([p[1] for p in points.values()], float)
    sl, ic = np.polyfit(x, y, 1)
    return {"slope": float(sl), "intercept": float(ic), "r": float(np.corrcoef(x, y)[0, 1])}


def loao(points: dict) -> dict:
    """Leave-one-arm-out: for each arm, fit the others and report observed - predicted."""
    out = {}
    for k, (x, y) in points.items():
        f = fit({a: p for a, p in points.items() if a != k})
        out[k] = {
            "slope": f["slope"],
            "intercept": f["intercept"],
            "r": f["r"],
            "predicted": f["intercept"] + f["slope"] * x,
            "error": y - (f["intercept"] + f["slope"] * x),
        }
    return out


def within_task_slope(per_task: dict) -> float:
    """Slope of success on risk after removing each task's mean (task fixed effects)."""
    xs, ys = [], []
    for pts in per_task.values():
        x = np.array([p[0] for p in pts.values()], float)
        y = np.array([p[1] for p in pts.values()], float)
        xs.append(x - x.mean())
        ys.append(y - y.mean())
    x, y = np.concatenate(xs), np.concatenate(ys)
    return float((x * y).sum() / (x * x).sum())


def _ci(v) -> list:
    return [round(float(np.percentile(v, 2.5)), 2), round(float(np.percentile(v, 97.5)), 2)]


def risk_points(group: str) -> dict:
    mr = json.loads((VC / "medoid_risk.json").read_text())["groups"][group]
    cc = json.loads((VC / "coupling_check.json").read_text())["groups"][group]
    out = {a: tuple(mr[a]) for a in ARMS if a != "cold50medoid"}
    out["cold50medoid"] = tuple(cc["cold50_d3:medoid_decoupled"])
    return out, mr["episodes"]


def success_matrix(data, tasks_filter):
    per = {a: data.get(arm) for a, arm in ARMS.items()}
    keys = sorted(set.intersection(*[set(k for k in d if tasks_filter(k[1])) for d in per.values()]))
    S = np.array([[per[a][k] for k in keys] for a in ARMS], float)
    return keys, S


def absolute_risk() -> dict:
    """Mean over probe episodes (nine tasks) of the held-out risk in mm, same construction as medoid_risk."""
    import medoid_risk as mr
    import coupling_check as cc

    alias = mr.ALIAS_BACK
    acc = {a: [] for a in ARMS}
    for f in sorted(glob.glob(str(ROOT / "data" / "cluster" / "vlabench" / "d3_probe" / "*.npz"))):
        z = np.load(f)
        if alias.get(str(z["task"]), str(z["task"])) == "select_toy":
            continue
        ep = {a: [] for a in ARMS}
        for j in range(len(z["decisions"])):
            warm, stored = z["warm"][j], z["stored_samples"][j]
            pool, ref = np.concatenate([stored, warm[:10]]), warm[10:]
            base = float(np.mean([mr.dist(p, ref).mean() for p in pool]))
            rel = mr.decision_risks(warm, stored, z["cold0"][j], z["cold50"][j])
            rel["cold50medoid"] = cc.cold_risks(warm, stored, z["cold50"][j])["medoid_decoupled"]
            for a in ARMS:
                ep[a].append(rel[a] * base * 1000.0)
        for a in ARMS:
            acc[a].append(float(np.mean(ep[a])))
    return {a: float(np.mean(v)) for a, v in acc.items()}


def main() -> int:
    probe = ROOT / "data" / "cluster" / "vlabench" / "d3_probe"
    if not glob.glob(str(probe / "*.npz")):
        print(
            f"no probe files in {probe.relative_to(ROOT)} (stored samples, not in the supplementary package); "
            "outputs left unchanged"
        )
        return 2
    import build_readme as br
    from scipy import stats
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    import pandas as pd

    rng = np.random.default_rng(0)
    data = br.Data(json.loads((ROOT / "results" / "experiments.json").read_text()))
    R9, eps9 = risk_points("other9")
    Rt, epst = risk_points("select_toy")
    keys9, S9 = success_matrix(data, lambda t: t != "select_toy")
    succ9 = 100 * S9.mean(axis=1)
    pts9 = {a: (R9[a][0], succ9[i]) for i, a in enumerate(ARMS)}
    res = {
        "note": "post hoc (S1); unit of the regression = arm (7 points), not episode",
        "points_9tasks": {a: [round(p[0], 4), round(p[1], 2)] for a, p in pts9.items()},
        "fit_9tasks": fit(pts9),
    }

    # 1a. paired episode bootstrap, stratified by (track, task); R drawn from its CI
    strata = {}
    for i, k in enumerate(keys9):
        strata.setdefault((k[0], k[1]), []).append(i)
    strata = [np.array(v) for v in strata.values()]
    se = {a: (R9[a][2] - R9[a][1]) / 3.92 for a in ARMS}
    B = 2000
    sl, ic, rr = [], [], []
    for _ in range(B):
        idx = np.concatenate([s[rng.integers(0, len(s), len(s))] for s in strata])
        y = 100 * S9[:, idx].mean(axis=1)
        x = np.array([R9[a][0] + rng.normal(0, se[a]) for a in ARMS])
        f = fit({a: (x[i], y[i]) for i, a in enumerate(ARMS)})
        sl.append(f["slope"])
        ic.append(f["intercept"])
        rr.append(f["r"])
    res["episode_bootstrap"] = {"slope_ci": _ci(sl), "intercept_ci": _ci(ic), "r_ci": _ci(rr), "B": B}

    # 1b. task bootstrap on the per-task points of O2
    o2 = json.loads((VC / "O2_task_slopes.json").read_text())["per_task"]
    per_task = {t: {a: tuple(v["points"][a]) for a in ARMS} for t, v in o2.items() if t != "select_toy"}
    tasks = sorted(per_task)
    sl, rr = [], []
    for _ in range(B):
        tt = [tasks[i] for i in rng.integers(0, len(tasks), len(tasks))]
        f = fit({a: (np.mean([per_task[t][a][0] for t in tt]), np.mean([per_task[t][a][1] for t in tt])) for a in ARMS})
        sl.append(f["slope"])
        rr.append(f["r"])
    res["task_bootstrap"] = {"slope_ci": _ci(sl), "r_ci": _ci(rr), "B": B, "tasks": len(tasks)}

    # 2. leave-one-arm-out
    lo = loao(pts9)
    res["leave_one_arm_out"] = {a: {k: round(v, 3) for k, v in d.items()} for a, d in lo.items()}
    res["leave_one_arm_out_summary"] = {
        "max_abs_error": round(max(abs(d["error"]) for d in lo.values()), 2),
        "slope_range": [round(min(d["slope"] for d in lo.values()), 1), round(max(d["slope"] for d in lo.values()), 1)],
        "r_range": [round(min(d["r"] for d in lo.values()), 3), round(max(d["r"] for d in lo.values()), 3)],
    }

    # 3. all ten tasks
    keys10, S10 = success_matrix(data, lambda t: True)
    succ10 = 100 * S10.mean(axis=1)
    R10 = {a: (eps9 * R9[a][0] + epst * Rt[a][0]) / (eps9 + epst) for a in ARMS}
    pts10 = {a: (R10[a], succ10[i]) for i, a in enumerate(ARMS)}
    res["points_10tasks"] = {a: [round(p[0], 4), round(p[1], 2)] for a, p in pts10.items()}
    res["fit_10tasks"] = fit(pts10)
    keyst, St = success_matrix(data, lambda t: t == "select_toy")
    ptst = {a: (Rt[a][0], 100 * St[i].mean()) for i, a in enumerate(ARMS)}
    res["fit_select_toy_only"] = fit(ptst)
    res["fit_select_toy_warm_only"] = fit({a: p for a, p in ptst.items() if a not in ("cold50", "cold50medoid")})

    # 4. robust fits
    x = np.array([p[0] for p in pts9.values()])
    y = np.array([p[1] for p in pts9.values()])
    ts = stats.theilslopes(y, x)
    res["theil_sen_9tasks"] = {
        "slope": round(float(ts[0]), 2),
        "intercept": round(float(ts[1]), 2),
        "slope_ci": [round(float(ts[2]), 2), round(float(ts[3]), 2)],
    }
    hub = sm.RLM(y, sm.add_constant(x), M=sm.robust.norms.HuberT()).fit()
    res["huber_9tasks"] = {"slope": round(float(hub.params[1]), 2), "intercept": round(float(hub.params[0]), 2)}
    x10 = np.array([p[0] for p in pts10.values()])
    y10 = np.array([p[1] for p in pts10.values()])
    ts10 = stats.theilslopes(y10, x10)
    res["theil_sen_10tasks"] = {
        "slope": round(float(ts10[0]), 2),
        "slope_ci": [round(float(ts10[2]), 2), round(float(ts10[3]), 2)],
    }

    # 5. within-task relation
    wt = within_task_slope(per_task)
    bs = []
    for _ in range(B):
        tt = [tasks[i] for i in rng.integers(0, len(tasks), len(tasks))]
        bs.append(within_task_slope({f"{t}#{j}": per_task[t] for j, t in enumerate(tt)}))
    res["within_task_fixed_effects"] = {
        "slope": round(wt, 2),
        "slope_ci_task_bootstrap": _ci(bs),
        "tasks_with_negative_slope": int(sum(o2[t]["slope"] < 0 for t in tasks)),
        "tasks": len(tasks),
    }
    df = pd.DataFrame([{"task": t, "R": p[0], "S": p[1]} for t, pts in per_task.items() for p in pts.values()])
    try:
        mm = smf.mixedlm("S ~ R", df, groups=df["task"], re_formula="~R").fit()
        ci = mm.conf_int().loc["R"].tolist()
        res["mixed_model"] = {
            "slope": round(float(mm.params["R"]), 2),
            "slope_ci": [round(ci[0], 2), round(ci[1], 2)],
            "converged": bool(mm.converged),
        }
    except Exception as e:  # report, do not hide
        res["mixed_model"] = {"error": repr(e)}

    # 6. absolute risk (mm)
    ab = absolute_risk()
    pts_abs = {a: (ab[a], succ9[i]) for i, a in enumerate(ARMS)}
    res["points_absolute_mm"] = {a: [round(p[0], 2), round(p[1], 2)] for a, p in pts_abs.items()}
    res["fit_absolute_mm"] = fit(pts_abs)

    for k in ("fit_9tasks", "fit_10tasks", "fit_select_toy_only", "fit_select_toy_warm_only", "fit_absolute_mm"):
        res[k] = {kk: round(v, 3) for kk, v in res[k].items()}
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if not k.startswith(("points", "leave_one_arm_out"))}, indent=1))
    print("LOAO", json.dumps(res["leave_one_arm_out_summary"]))
    print(f"wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
