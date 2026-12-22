#!/usr/bin/env python3
"""S7 (post hoc data; decision rule in results/experiments.json, registered before F_A was computed for any LIBERO pair):
does the medoid's gain follow the rate of execution-type failures?

Decomposition model: Q(s, a) ~ q(s, k) - kappa * d(a, a*_k). Consensus only repairs execution error around the right mode
(type A: the episode fails after partial progress); it does not repair a wrong intent or a missing skill (type B: no
progress). Hence gain ~ c * F_A * dR, with one c for every pair. c is calibrated on VLABench pi0.5 (9 tasks) and the
gains of the five LIBERO pairs are predicted. Controls calibrated the same way: N2 gain ~ c2 * F * dR (all failures),
N3 gain ~ c3 * S * T * dR (multiplicative model, dP/dR = -lambda T P).

Type A, broad (primary): VLABench, failure with intention_score = 1 or progress_score > 0; LIBERO, failure in which at least
one goal predicate became true after step 0 (subgoals.csv; corrected 2026-12-11, see achieved), on tasks with >= 2 goal predicates. Narrow (VLABench only): intention = 1.

  python analysis/failure_decomposition.py  ->  results/failure_decomposition.json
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
OUT = ROOT / "results" / "failure_decomposition.json"
SUB = ROOT / "data" / "cluster_extra" / "outputs" / "libero"
PRO = ["libero_10_object", "libero_10_env"]


def vlabench_type(success, intention, progress, narrow: bool = False) -> str:
    if int(success):
        return "S"
    if float(intention) >= 1 or (not narrow and float(progress) > 0):
        return "A"
    return "B"


def libero_type(success, n_true: int) -> str:
    return "S" if int(success) else ("A" if n_true >= 1 else "B")


def achieved(first_true_step: str) -> bool:
    """A goal predicate that became true during the episode. "0" = already true in the initial state (the stove of
    LIBERO-10 task 8 starts on in every trial), which is not progress of the robot."""
    return first_true_step.strip() not in ("", "-1", "None", "nan", "0")


def calibrate(gain: float, x: float, dR: float) -> float:
    return gain / (x * dR)


def predict(c: float, x: float, dR: float) -> float:
    return c * x * dR


def sse(obs: list, pred: list) -> float:
    return float(sum(((o["diff"] - p) / ((o["hi"] - o["lo"]) / 3.92)) ** 2 for o, p in zip(obs, pred)))


def _rows(pattern: str) -> list:
    out = []
    for f in sorted(glob.glob(str(pattern))):
        out += list(csv.DictReader(open(f)))
    return out


def vlabench_episodes(arm: str, narrow: bool = False) -> dict:
    eps = {}
    for r in _rows(ROOT / "results" / "vlabench" / "cluster" / "T*" / arm / "*" / "episodes.csv"):
        if r["task"] == "select_toy":
            continue
        eps[(r["track"], r["task"], r["episode"])] = {
            "type": vlabench_type(r["success"], r["intention_score"], r["progress_score"], narrow),
            "T": float(r["n_decisions"]),
            "partial_ok": True,
        }
    return eps


def libero_episodes(run: str, suites, arm: str) -> dict:
    eps = {}
    for su in suites:
        true, npred = {}, {}
        for r in _rows(SUB / run / su / arm / "subgoals.csv"):
            t = r["task_id"]
            npred.setdefault(t, set()).add(r["predicate_idx"])
            true[(t, r["trial_id"])] = true.get((t, r["trial_id"]), 0) + int(achieved(r["first_true_step"]))
        for r in _rows(ROOT / "results" / "libero" / run / su / arm / "episodes.csv"):
            t = r["task_id"]
            eps[(su, t, r["trial_id"])] = {
                "type": libero_type(r["success"], true.get((t, r["trial_id"]), 0)),
                "T": float(r["n_decisions"]),
                "partial_ok": len(npred.get(t, ())) >= 2,
            }
    return eps


def rates(eps: dict) -> dict:
    v = list(eps.values())
    ok = [e for e in v if e["partial_ok"]]
    return {
        "episodes": len(v),
        "S": 100 * np.mean([e["type"] == "S" for e in v]),
        "F": 100 * np.mean([e["type"] != "S" for e in v]),
        "F_A": 100 * np.mean([e["type"] == "A" for e in ok]),
        "F_B": 100 * np.mean([e["type"] == "B" for e in ok]),
        "T": float(np.mean([e["T"] for e in v])),
    }


def paired_change(a: dict, b: dict, rng, n: int = 2000) -> dict:
    """medoid (a) - sample0 (b) change of the A and B failure rates, paired by episode, on partial-ok tasks."""
    keys = [k for k in a if k in b and a[k]["partial_ok"]]
    out = {"pairs": len(keys)}
    for t in ("A", "B"):
        d = np.array([(a[k]["type"] == t) - (b[k]["type"] == t) for k in keys], float) * 100
        bs = rng.choice(d, (n, d.size)).mean(1)
        out[f"d_F_{t}"] = [round(float(d.mean()), 2), *np.percentile(bs, [2.5, 97.5]).round(2).tolist()]
    return out


def main() -> int:
    import build_readme as br

    rng = np.random.default_rng(0)
    data = br.Data(json.loads((ROOT / "results" / "experiments.json").read_text()))
    r1 = json.loads((ROOT / "results" / "robocasa" / "cluster" / "R1_risk.json").read_text())["groups"]
    l3a = json.loads((ROOT / "results" / "libero" / "cluster" / "L3a_risk.json").read_text())
    l3b = json.loads((ROOT / "results" / "libero" / "cluster_pi0" / "L3b_risk.json").read_text())
    l4 = json.loads((ROOT / "results" / "libero" / "L4_X2_risk.json").read_text())
    g9 = br.compare(data, "vclu:medoid_h8", "vclu:sample0_h8", {"exclude_tasks": ["select_toy"]})
    pairs = {
        "vlabench_pi05": (
            vlabench_episodes("sample0_h8"),
            vlabench_episodes("medoid_h8"),
            g9,
            r1["vlabench_h8"]["dR_sample0_minus_medoid10"][0],
        ),
        "libero_pi05": (
            libero_episodes("cluster", ["libero_10"], "sample0_h8"),
            libero_episodes("cluster", ["libero_10"], "medoid_h8"),
            l3a["libero_gain"],
            l3a["groups"]["libero_sample0_h8_banks"]["dR_sample0_minus_medoid10"][0],
        ),
        "libero_pi0": (
            libero_episodes("cluster_pi0", ["libero_10"], "sample0_h8"),
            libero_episodes("cluster_pi0", ["libero_10"], "medoid_h8"),
            l3b["gain"],
            l3b["groups"]["libero_pi0_sample0_h8_banks"]["dR_sample0_minus_medoid10"][0],
        ),
    }
    for name, run, key in (
        ("liberopro_pi05", "cluster", "libclu"),
        ("liberopro_pi0", "cluster_pi0", "libpi0"),
        ("liberopro_groot", "cluster_groot", "libgroot"),
    ):
        pairs[name] = (
            libero_episodes(run, PRO, "sample0_h8"),
            libero_episodes(run, PRO, "medoid_h8"),
            l4[key]["gain"],
            l4[key]["dR_sample0_minus_medoid10"][0],
        )

    res = {"note": "S7, post hoc data, registered rule; rates in % of episodes of sample0_h8", "pairs": {}}
    for name, (s0, med, g, dR) in pairs.items():
        r = rates(s0)
        res["pairs"][name] = {
            **{k: round(v, 2) for k, v in r.items()},
            "dR": round(dR, 4),
            "gain": {k: round(g[k], 2) for k in ("diff", "lo", "hi")},
            "P_b": paired_change(med, s0, rng),
        }
    res["pairs"]["vlabench_pi05"]["F_A_narrow"] = round(rates(vlabench_episodes("sample0_h8", narrow=True))["F_A"], 2)

    ref = res["pairs"]["vlabench_pi05"]
    models = {
        "decomposition": lambda p: p["F_A"],
        "N2_all_failures": lambda p: p["F"],
        "N3_multiplicative": lambda p: p["S"] * p["T"],
    }
    lib = [k for k in res["pairs"] if k != "vlabench_pi05"]
    obs = [res["pairs"][k]["gain"] for k in lib]
    res["models"] = {}
    for m, x in models.items():
        c = calibrate(ref["gain"]["diff"], x(ref), ref["dR"])
        pred = [predict(c, x(res["pairs"][k]), res["pairs"][k]["dR"]) for k in lib]
        inside = {k: bool(o["lo"] <= p <= o["hi"]) for k, o, p in zip(lib, obs, pred)}
        res["models"][m] = {
            "c": round(c, 4),
            "pred": {k: round(p, 2) for k, p in zip(lib, pred)},
            "inside": inside,
            "n_inside": sum(inside.values()),
            "sse": round(sse(obs, pred), 2),
        }
    d = res["models"]["decomposition"]
    D1 = d["n_inside"] >= 4
    D2 = d["sse"] < min(res["models"]["N2_all_failures"]["sse"], res["models"]["N3_multiplicative"]["sse"])
    res["grade"] = {"D1": D1, "D2": D2, "verdict": "SUPPORTED" if D1 and D2 else "REJECTED" if not D1 else "PARTIAL"}
    for k, v in res["pairs"].items():
        print(k, json.dumps(v))
    for k, v in res["models"].items():
        print(k, json.dumps(v))
    print("grade", json.dumps(res["grade"]))
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
