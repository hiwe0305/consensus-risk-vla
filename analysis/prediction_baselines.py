#!/usr/bin/env python3
"""S17 (post hoc, 19/12/2026): does held-out risk add predictive value, and how uncertain are the prediction errors?

A pre-submission review asked two things about the six prospective VLABench pi0.5 arms (Table 2, nine tasks):
  D1. Baselines. Every predictor below is built from the seven fitted arms only, never from a prospective arm:
        eq4_7arm        OLS line on all seven fitted arms (Eq. 4)
        two_point       line through Single (sample0) and the 20-sample Medoid
        three_point     OLS line on Single and the 5- and 20-sample Medoid (the calibration the paper recommends)
        flat_medoid     the default 20-sample Medoid's success for every arm (the flat-effect null)
        lookup_no_risk  no risk at all: success interpolated linearly in noise scale s within each family (single
                        sample: s = 0.5, 1; 20-sample medoid: s = 0.5, 1), clamped outside; a distance change
                        (lambda_rot) has no fitted analogue, so those arms get the default Medoid
  D2. Uncertainty of e_j = observed - predicted, paired episode bootstrap stratified by (track, task), all thirteen
      arms resampled together; each arm's R_rel drawn from N(point, SE) with SE = CI width / 3.92 (the lambda arms
      store no CI and borrow the 20-sample Medoid's SE, same probe and pool).
        locked  coefficients fixed at the full-data fit; only the prospective arms are resampled
        refit   the whole procedure is repeated, predictors refitted in each replicate
All risks are the corrected (twin-free) held-out estimates of Table 2; the unit of every fit is the arm.

  python analysis/prediction_baselines.py  ->  results/vlabench/cluster/prediction_baselines.json
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VC = ROOT / "results" / "vlabench" / "cluster"
OUT = VC / "prediction_baselines.json"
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
# (family, noise scale s) of the arms the no-risk lookup can place; None = no fitted analogue
FAMILY = {
    "sample0": ("single", 1.0),
    "cold50": ("single", 0.5),
    "medoid_20": ("medoid", 1.0),
    "cold50medoid": ("medoid", 0.5),
    "cold25medoid": ("medoid", 0.25),
    "cold75medoid": ("medoid", 0.75),
    "cold75": ("single", 0.75),
}
PREDICTORS = ("eq4_7arm", "two_point", "three_point", "flat_medoid", "lookup_no_risk")


def _line(points: list[tuple[float, float]]) -> tuple[float, float]:
    x, y = np.array(points, float).T
    slope, intercept = np.polyfit(x, y, 1)
    return float(slope), float(intercept)


def _lookup(fitted: dict, arm: str) -> float:
    if arm not in FAMILY:
        return fitted["medoid_20"][1]
    fam, s = FAMILY[arm]
    pts = sorted((FAMILY[a][1], fitted[a][1]) for a in fitted if a in FAMILY and FAMILY[a][0] == fam)
    xs, ys = zip(*pts)
    return float(np.interp(s, xs, ys))  # np.interp clamps outside the fitted range


def predict_all(fitted: dict, r_new: dict) -> dict:
    """fitted: arm -> (R_rel, success %), the seven fitted arms; r_new: prospective arm -> R_rel."""
    lines = {
        "eq4_7arm": _line(list(fitted.values())),
        "two_point": _line([fitted["sample0"], fitted["medoid_20"]]),
        "three_point": _line([fitted["sample0"], fitted["medoid_5"], fitted["medoid_20"]]),
    }
    out = {name: {a: sl * r + ic for a, r in r_new.items()} for name, (sl, ic) in lines.items()}
    out["flat_medoid"] = {a: fitted["medoid_20"][1] for a in r_new}
    out["lookup_no_risk"] = {a: _lookup(fitted, a) for a in r_new}
    return out


def error_summary(pred: dict, obs: dict) -> dict:
    e = {a: obs[a] - pred[a] for a in pred}
    v = np.array(list(e.values()))
    return {
        "errors": e,
        "mae": float(np.abs(v).mean()),
        "rmse": float(np.sqrt((v**2).mean())),
        "max_abs": float(np.abs(v).max()),
        "within_3": int((np.abs(v) <= 3.0).sum()),
    }


def _ci(v) -> list:
    return [round(float(np.percentile(v, 2.5)), 2), round(float(np.percentile(v, 97.5)), 2)]


def load_risks() -> dict:
    """arm -> (point, SE) of the corrected held-out R_rel on the nine regular tasks."""
    mr = json.loads((VC / "medoid_risk.json").read_text())["groups"]["other9"]
    cc = json.loads((VC / "coupling_check.json").read_text())["groups"]["other9"]
    ms = json.loads((VC / "metric_sensitivity.json").read_text())["groups"]["other9"]
    src = {a: mr[a] for a in FITTED if a != "cold50medoid"}
    src["cold50medoid"] = cc["cold50_d3:medoid_decoupled"]
    src["cold25medoid"] = cc["cold25:medoid_decoupled"]
    src["cold75medoid"] = cc["cold75:medoid_decoupled"]
    src["cold75"] = cc["cold75:single"]
    out = {a: (float(p), (float(hi) - float(lo)) / 3.92) for a, (p, lo, hi) in src.items()}
    se_m20 = out["medoid_20"][1]
    for arm, key in (("w1_lambda0", "lambda_0.0"), ("w1_lambda0.01", "lambda_0.01"), ("w1_lambda0.20", "lambda_0.2")):
        out[arm] = (float(ms[key]["R_rel"]), se_m20)
    return out


def success_matrix() -> tuple[list, np.ndarray]:
    sys.path.insert(0, str(ROOT / "analysis"))
    sys.path.insert(0, str(ROOT / "flowbased_aac"))
    import build_readme as br

    data = br.Data(json.loads((ROOT / "results" / "experiments.json").read_text()))
    per = {a: data.get(arm) for a, arm in {**FITTED, **PROSPECTIVE}.items()}
    keys = sorted(set.intersection(*[{k for k in d if k[1] != "select_toy"} for d in per.values()]))
    return keys, np.array([[per[a][k] for k in keys] for a in per], float)


def main(B: int = 2000) -> int:
    rng = np.random.default_rng(0)
    risks = load_risks()
    keys, S = success_matrix()
    arms = list(FITTED) + list(PROSPECTIVE)
    succ = dict(zip(arms, 100 * S.mean(axis=1)))
    fitted = {a: (risks[a][0], succ[a]) for a in FITTED}
    r_new = {a: risks[a][0] for a in PROSPECTIVE}
    obs = {a: succ[a] for a in PROSPECTIVE}
    preds = predict_all(fitted, r_new)
    point = {n: error_summary(preds[n], obs) for n in PREDICTORS}

    strata = {}
    for i, k in enumerate(keys):
        strata.setdefault((k[0], k[1]), []).append(i)
    strata = [np.array(v) for v in strata.values()]
    lines = {n: _line(list(fitted.values())) for n in ("eq4_7arm",)}
    sl0, ic0 = lines["eq4_7arm"]

    locked_e = {a: [] for a in PROSPECTIVE}
    locked_mae, locked_all3 = [], []
    refit = {n: {"mae": [], "max_abs": [], "all_within_3": []} for n in PREDICTORS}
    dmae = {n: [] for n in PREDICTORS if n != "eq4_7arm"}
    for _ in range(B):
        idx = np.concatenate([s[rng.integers(0, len(s), len(s))] for s in strata])
        ys = dict(zip(arms, 100 * S[:, idx].mean(axis=1)))
        rs = {a: risks[a][0] + rng.normal(0, risks[a][1]) for a in arms}
        ob = {a: ys[a] for a in PROSPECTIVE}
        lk = error_summary({a: sl0 * rs[a] + ic0 for a in PROSPECTIVE}, ob)
        for a in PROSPECTIVE:
            locked_e[a].append(lk["errors"][a])
        locked_mae.append(lk["mae"])
        locked_all3.append(lk["within_3"] == len(PROSPECTIVE))
        pr = predict_all({a: (rs[a], ys[a]) for a in FITTED}, {a: rs[a] for a in PROSPECTIVE})
        summ = {n: error_summary(pr[n], ob) for n in PREDICTORS}
        for n in PREDICTORS:
            refit[n]["mae"].append(summ[n]["mae"])
            refit[n]["max_abs"].append(summ[n]["max_abs"])
            refit[n]["all_within_3"].append(summ[n]["within_3"] == len(PROSPECTIVE))
        for n in dmae:
            dmae[n].append(summ["eq4_7arm"]["mae"] - summ[n]["mae"])

    r2 = lambda x: round(float(x), 2)  # noqa: E731
    res = {
        "note": "post hoc (S17, 19/12/2026); predictors built from the seven fitted arms only; nine tasks; "
        "errors = observed - predicted (pts); corrected held-out R_rel",
        "B": B,
        "episodes_per_arm": len(keys),
        "observed": {a: r2(v) for a, v in obs.items()},
        "R_rel": {a: round(risks[a][0], 4) for a in arms},
        "point": {
            n: {
                "predictions": {a: r2(v) for a, v in preds[n].items()},
                "errors": {a: r2(v) for a, v in point[n]["errors"].items()},
                "mae": r2(point[n]["mae"]),
                "rmse": r2(point[n]["rmse"]),
                "max_abs": r2(point[n]["max_abs"]),
                "within_3": point[n]["within_3"],
            }
            for n in PREDICTORS
        },
        "locked_eq4": {
            "error_ci": {a: _ci(v) for a, v in locked_e.items()},
            "mae_ci": _ci(locked_mae),
            "p_all_within_3": r2(np.mean(locked_all3)),
        },
        "refit": {
            n: {
                "mae_ci": _ci(v["mae"]),
                "max_abs_ci": _ci(v["max_abs"]),
                "p_all_within_3": r2(np.mean(v["all_within_3"])),
            }
            for n, v in refit.items()
        },
        "mae_difference_eq4_minus": {
            n: {"est": r2(point["eq4_7arm"]["mae"] - point[n]["mae"]), "ci": _ci(v)} for n, v in dmae.items()
        },
    }
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: res[k] for k in ("point", "locked_eq4", "refit", "mae_difference_eq4_minus")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
