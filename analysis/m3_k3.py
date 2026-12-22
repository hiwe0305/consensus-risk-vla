#!/usr/bin/env python3
"""K3 and M3 (results/experiments.json): predictions, the hot arm's noise scale and the registered verdicts.

K3  nmedoid_h8 = KeyStone's metric without its clustering (rank_select.select_nmedoid). Risk at the K1 probe:
    dR = R_rel(nmedoid) - R_rel(medoid); prediction nmedoid_h8 - medoid_h8 = SLOPE x dR (nine tasks). Contrasts:
    D_metric = S(nmedoid) - S(medoid) (observed), D_cluster = S(keystone) - S(nmedoid), e_K3 = D_metric - prediction.
    Verdict as K1 (FOLLOWS / BELOW / ABOVE: prediction inside / above / below the 95% CI of D_metric), then
      H1 metric     K3 BELOW and the CI of D_cluster contains 0
      H2 clustering K3 FOLLOWS and the CI of D_cluster lies below 0
      H3 mixed      any other combination
M3-A rank18_h8 (R_rel 1.5333 at the D3 probe). Four forms fitted on the 7 calibration arms only (least squares on the
    success fraction): linear, exponential, logistic, power. Prediction intervals: parametric bootstrap of the arms'
    successes (binomial, n = 2210 each) and refit. A form is CONSISTENT if |observed - prediction| <= 3 points
    (primary) and its 95% prediction interval widened by the observed binomial CI overlaps the observation (secondary).
M3-B hot<100 tau*>_h8 = sample 0 with initial noise x tau*. tau* from the hot probe (tools/cluster/hprobe_query.py)
    joined with the K1 probe: R_rel(hot, tau) = mean held-out risk of the 4 hot samples / mean risk of the 20 warm pool
    samples (the K1 probe's base); target = R_rel(rank 17) at the K1 probe; tau* = argmin |R_hot - target| over the
    grid (matched if |dR| <= 0.02). Verdict on the nine tasks, d = hot - rank17_h8 (paired):
      FORM      CI of d contains 0 and hot success > linear prediction at its R + 3  (the curvature is common)
      SELECTOR  CI of d lies below 0 and |hot - linear prediction| <= 3             (rank17's excess is the selector's)
      MIXED     otherwise

  python analysis/m3_k3.py  ->  results/vlabench/cluster/m3_k3.json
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
OUT = ROOT / "results" / "vlabench" / "cluster" / "m3_k3.json"
LAW = ROOT / "results" / "vlabench" / "cluster" / "law_robustness.json"
KPROBE = ROOT / "data" / "cluster" / "vlabench" / "k_probe"
HPROBE = ROOT / "data" / "cluster" / "vlabench" / "h_probe"
SLOPE = -43.36
R_RANK18_D3 = 1.5333
BAND, MATCH_TOL, N_ARM, N_BOOT = 3.0, 0.02, 2210, 4000
NINE = {"exclude_tasks": ["select_toy"]}

FORMS = {
    "linear": (lambda r, a, b: a - b * r, (0.69, 0.43)),
    "exponential": (lambda r, a, b: np.exp(a - b * r), (0.03, 1.4)),
    "logistic": (lambda r, a, b: 1 / (1 + np.exp(-(a - b * r))), (1.0, 2.0)),
    "power": (lambda r, a, b: a * r ** (-b), (0.26, 1.2)),
}


def fit_forms(R: np.ndarray, p: np.ndarray, at: float, n_boot: int = N_BOOT, seed: int = 0) -> dict:
    """Point prediction (percent) at R = at and a 95% interval from a parametric bootstrap of the arms."""
    from scipy.optimize import curve_fit
    rng = np.random.default_rng(seed)
    out = {}
    for name, (f, p0) in FORMS.items():
        c, _ = curve_fit(f, R, p, p0=p0, maxfev=20000)
        draws = []
        for _ in range(n_boot):
            pb = rng.binomial(N_ARM, p) / N_ARM
            try:
                cb, _ = curve_fit(f, R, pb, p0=c, maxfev=20000)
                draws.append(100 * f(at, *cb))
            except RuntimeError:
                continue
        out[name] = {"coef": [round(float(x), 5) for x in c], "pred": round(float(100 * f(at, *c)), 2),
                     "pi95": [round(float(np.percentile(draws, 2.5)), 2), round(float(np.percentile(draws, 97.5)), 2)],
                     "rmse_in": round(float(100 * np.sqrt(np.mean((p - f(R, *c)) ** 2))), 2)}
    return out


def k3_verdict(pred: float, lo: float, hi: float, cl_lo: float, cl_hi: float) -> dict:
    v = "FOLLOWS" if lo <= pred <= hi else ("BELOW" if hi < pred else "ABOVE")
    cluster_zero = cl_lo <= 0 <= cl_hi
    h = "H1 metric" if v == "BELOW" and cluster_zero else ("H2 clustering" if v == "FOLLOWS" and cl_hi < 0 else "H3 mixed")
    return {"verdict": v, "hypothesis": h}


def m3a_verdicts(obs: float, obs_lo: float, obs_hi: float, forms: dict) -> dict:
    return {n: {"error": round(obs - f["pred"], 2), "within_band": bool(abs(obs - f["pred"]) <= BAND),
                "pi_overlaps": bool(not (obs_hi < f["pi95"][0] or obs_lo > f["pi95"][1]))} for n, f in forms.items()}


def m3b_verdict(d_lo: float, d_hi: float, hot: float, lin_pred: float) -> str:
    if d_lo <= 0 <= d_hi and hot > lin_pred + BAND:
        return "FORM"
    if d_hi < 0 and abs(hot - lin_pred) <= BAND:
        return "SELECTOR"
    return "MIXED"


def choose_tau(r_hot: dict, target: float) -> dict:
    tau = min(r_hot, key=lambda t: (abs(r_hot[t] - target), t))
    return {"tau": tau, "R_hot": round(r_hot[tau], 4), "target": round(target, 4),
            "dR": round(r_hot[tau] - target, 4), "matched": abs(r_hot[tau] - target) <= MATCH_TOL}


def dist_stats(v: np.ndarray) -> dict:
    return {"mean": round(float(v.mean()), 4), "sd": round(float(v.std()), 4), "median": round(float(np.median(v)), 4),
            **{f"p{q}": round(float(np.percentile(v, q)), 4) for q in (10, 90, 95)}}


def probe_risks():
    """Per-decision R_rel at the K1 probe for medoid / nmedoid / keystone / rank17 / rank18, and hot samples per tau."""
    import medoid_risk as mr
    from flowbased_aac.ccs import select_keystone
    from flowbased_aac.rank_select import consensus_order, select_nmedoid
    rows = []
    for f in sorted(glob.glob(str(KPROBE / "*.npz"))):
        if ".tmp." in f:
            continue
        z = np.load(f)
        task = mr.ALIAS_BACK.get(str(z["task"]), str(z["task"]))
        h = HPROBE / Path(f).name
        zh = np.load(h) if h.exists() else None
        for j in range(len(z["decisions"])):
            P, Pn, ref = (np.asarray(z[k][j], float) for k in ("pool", "pool_norm", "ref"))
            base = float(np.mean([mr.dist(p, ref).mean() for p in P]))
            R = lambda x: float(mr.dist(x, ref).mean()) / base
            order = consensus_order(P, 8)
            row = {"task": task, "ep": Path(f).stem, "medoid": R(P[order[0]]), "rank17": R(P[order[17]]),
                   "rank18": R(P[order[18]]), "nmedoid": R(P[select_nmedoid(Pn)["index"]]),
                   "keystone": R(P[select_keystone(Pn)["index"]])}
            if zh is not None:
                for k in zh.files:
                    if k.startswith("hot"):
                        row[k] = float(np.mean([R(x) for x in np.asarray(zh[k][j], float)]))
            rows.append(row)
    return rows


def main() -> int:
    import build_readme as br
    law = json.loads(LAW.read_text())["points_9tasks"]
    R7 = np.array([v[0] for v in law.values()]); p7 = np.array([v[1] for v in law.values()]) / 100
    out = {"M3A_forms_at_rank18": fit_forms(R7, p7, R_RANK18_D3)}
    rows = probe_risks()
    nine = [r for r in rows if r["task"] != "select_toy"]
    eps = sorted({r["ep"] for r in nine})
    ep_mean = lambda k: np.array([np.mean([r[k] for r in nine if r["ep"] == e]) for e in eps])
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(eps), (2000, len(eps)))
    med = ep_mean("medoid")
    dR = ep_mean("nmedoid") - med
    b = dR[idx].mean(1)
    pred_k3 = SLOPE * float(dR.mean())
    out["K3"] = {"probe_decisions": len(nine), "R_rel": {k: round(float(ep_mean(k).mean()), 4) for k in
                                                         ("medoid", "nmedoid", "keystone", "rank17", "rank18")},
                 "dR_nmedoid": [round(float(dR.mean()), 4), round(float(np.percentile(b, 2.5)), 4),
                                round(float(np.percentile(b, 97.5)), 4)],
                 "predicted_diff": round(pred_k3, 2)}
    hot_keys = sorted(k for k in nine[0] if k.startswith("hot")) if nine else []
    if hot_keys:
        r_hot = {int(k[3:]) / 100: float(ep_mean(k).mean()) for k in hot_keys}
        ch = choose_tau(r_hot, float(ep_mean("rank17").mean()))
        key = f"hot{round(100 * ch['tau'])}"
        ch["R_hot_by_tau"] = {str(t): round(v, 4) for t, v in sorted(r_hot.items())}
        ch["distribution"] = {"rank17": dist_stats(np.array([r["rank17"] for r in nine])),
                              key: dist_stats(np.array([r[key] for r in nine]))}
        ch["per_task"] = {t: {"rank17": round(float(np.mean([r["rank17"] for r in nine if r["task"] == t])), 4),
                              key: round(float(np.mean([r[key] for r in nine if r["task"] == t])), 4)}
                          for t in sorted({r["task"] for r in nine})}
        ch["arm"] = f"{key}_h8"
        ch["linear_pred_at_R_hot"] = round(69.24 + SLOPE * ch["R_hot"], 2)
        out["M3B_tau"] = ch

    data = br.Data(json.loads((ROOT / "results" / "experiments.json").read_text()))

    def cmp(a, b_):
        try:
            c = br.compare(data, f"vclu:{a}", f"vclu:{b_}", NINE)
        except Exception:
            return None
        return c if c and c["n"] == N_ARM else None

    def success(arm):
        try:
            r = data.get(f"vclu:{arm}")
        except Exception:
            return None
        keys = [k for k in r if k[1] != "select_toy"] if r else []
        if len(keys) != N_ARM:
            return None
        s = np.array([r[k] for k in keys], float)
        se = np.sqrt(s.mean() * (1 - s.mean()) / len(s))
        return 100 * s.mean(), 100 * (s.mean() - 1.96 * se), 100 * (s.mean() + 1.96 * se)

    c, cl = cmp("nmedoid_h8", "medoid_h8"), cmp("keystone_h8", "nmedoid_h8")
    if c and cl:
        out["K3"].update({"D_metric": [round(c["diff"], 2), round(c["lo"], 2), round(c["hi"], 2)],
                          "D_cluster": [round(cl["diff"], 2), round(cl["lo"], 2), round(cl["hi"], 2)],
                          "e_K3": round(c["diff"] - pred_k3, 2),
                          **k3_verdict(pred_k3, c["lo"], c["hi"], cl["lo"], cl["hi"])})
    s18 = success("rank18_h8")
    if s18:
        out["M3A"] = {"observed": [round(x, 2) for x in s18],
                      "forms": m3a_verdicts(s18[0], s18[1], s18[2], out["M3A_forms_at_rank18"])}
    if hot_keys:
        arm = out["M3B_tau"]["arm"]
        sh, d = success(arm), cmp(arm, "rank17_h8")
        if sh and d:
            lin = out["M3B_tau"]["linear_pred_at_R_hot"]
            out["M3B"] = {"observed": [round(x, 2) for x in sh], "d_vs_rank17": [round(d["diff"], 2), round(d["lo"], 2),
                                                                                  round(d["hi"], 2)],
                          "verdict": m3b_verdict(d["lo"], d["hi"], sh[0], lin)}
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
