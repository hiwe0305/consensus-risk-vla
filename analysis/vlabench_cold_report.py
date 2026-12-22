#!/usr/bin/env python3
"""VLABench: cold sampling (scaled initial flow noise) and small-N medoid vs sample0_h8 / medoid_h8 -> <run>/REPORT_COLD.md.

Arms (every comparison is paired on the (track, task, episode) keys the two arms share):
  cold50_h8, cold0_h8     sample 0 of the 20-sample server with initial noise x 0.5 / x 0     (experiment 1)
  cold50n1_h8             ONE-sample server, noise x 0.5                                       (M1: true 1x cost)
  cold25_h8, cold75_h8    noise x 0.25 / x 0.75 on the 20-sample server, tracks T1 and T4     (M2: scale sweep)
  medoidn5_h8, medoidn3_h8  medoid of 5 / 3 samples                                            (M3)
  sample0_h8 (noise x 1, sample 0), medoid_h8 (medoid of 20), fixed_8                          (references)

Pre-set criteria (docs/OUTLIER_REJECTION_idea.md, docs/archive/PLAN_2026-11-30.md):
  experiment 1, per cold arm: PASS if diff vs sample0_h8 >= +6 pp with the 95% CI above 0 AND diff vs medoid_h8 >= -3 pp;
                              STOP if diff vs sample0_h8 < +3 pp; otherwise PARTIAL
  M1: cold50n1_h8 not more than 2 pp below cold50_h8          M3: medoidn5_h8 not more than 2 pp below medoid_h8
Paired: McNemar exact, bootstrap stratified by track x task, Holm within each family.

    .venv-vlabench/bin/python analysis/vlabench_cold_report.py outputs/vlabench/full
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from robocasa_report import holm, mcnemar_exact, strat_bootstrap, wilson  # noqa: E402
from vlabench_ccs_report import TRACKS, fmt_cmp, read_csv, table  # noqa: E402

ARMS = [
    "sample0_h8",
    "cold75_h8",
    "cold50_h8",
    "cold25_h8",
    "cold0_h8",
    "cold50n1_h8",
    "medoidn3_h8",
    "medoidn5_h8",
    "medoid_h8",
    "fixed_8",
]
EXP1 = [(c, r) for c in ("cold50_h8", "cold0_h8") for r in ("sample0_h8", "medoid_h8")]
FOLLOW = [
    ("cold50n1_h8", "cold50_h8"),
    ("cold50n1_h8", "sample0_h8"),
    ("cold50n1_h8", "medoid_h8"),
    ("medoidn5_h8", "medoid_h8"),
    ("medoidn5_h8", "sample0_h8"),
    ("medoidn3_h8", "medoid_h8"),
    ("cold50n1_h8", "medoidn5_h8"),
]
SWEEP = [
    ("cold75_h8", "sample0_h8"),
    ("cold25_h8", "sample0_h8"),
    ("cold75_h8", "cold50_h8"),
    ("cold25_h8", "cold50_h8"),
    ("cold25_h8", "cold0_h8"),
]
OTHER = [("cold50_h8", "fixed_8"), ("cold0_h8", "fixed_8"), ("cold50_h8", "cold0_h8"), ("medoid_h8", "sample0_h8")]


def compare(ep, a, b):
    keys = sorted(set(ep[a]) & set(ep[b]))
    x = np.array([int(ep[a][k]["success"]) for k in keys])
    y = np.array([int(ep[b][k]["success"]) for k in keys])
    strata = np.array([f"{k[0]}/{k[1]}" for k in keys])
    bb = int(((x == 1) & (y == 0)).sum())
    cc = int(((x == 0) & (y == 1)).sum())
    lo, hi = strat_bootstrap(x, y, strata)
    return {
        "a": a,
        "b": b,
        "n": len(keys),
        "tracks": sorted({k[0] for k in keys}),
        "diff_pp": 100 * float(x.mean() - y.mean()),
        "ci95_pp": [100 * lo, 100 * hi],
        "a_only": bb,
        "b_only": cc,
        "p_mcnemar": mcnemar_exact(bb, cc),
    }


def family(ep, pairs):
    cs = [compare(ep, a, b) for a, b in pairs if a in ep and b in ep]
    for c, p in zip(cs, holm([c["p_mcnemar"] for c in cs])):
        c["p_holm"] = p
    return cs


def verdict_exp1(vs_sample0: dict, vs_medoid: dict) -> str:
    if vs_sample0["diff_pp"] < 3:
        return "STOP"
    if vs_sample0["diff_pp"] >= 6 and vs_sample0["ci95_pp"][0] > 0 and vs_medoid["diff_pp"] >= -3:
        return "PASS"
    return "PARTIAL"


def main(run) -> int:
    run = Path(run)
    ep = {}
    for a in ARMS:
        for tr in TRACKS:
            for r in read_csv(f"{run}/{tr}/{a}/*/episodes.csv"):
                ep.setdefault(a, {})[(tr, r["task"], int(r["episode"]))] = r
    arms = [a for a in ARMS if a in ep]
    rep = {"arms": arms, "episodes": {a: len(ep[a]) for a in arms}}
    md = [
        "# VLABench: cold sampling and small-N medoid",
        "",
        f"*`analysis/vlabench_cold_report.py` on `{run}`. Every comparison is paired on the episodes both arms have. "
        "cold50 / cold0 / cold25 / cold75 run on the 20-sample server and execute sample 0 (the only difference from "
        "sample0_h8 is the noise scale); cold50n1 uses a one-sample server.*",
        "",
    ]

    # 1. success per track (own episodes) and call latency
    rows = []
    for a in arms:
        row = [a, len(ep[a])]
        for tr in TRACKS:
            v = [int(r["success"]) for k, r in ep[a].items() if k[0] == tr]
            row.append(f"{100 * np.mean(v):.1f}" if v else "-")
        s = np.array([int(r["success"]) for r in ep[a].values()])
        lo, hi = wilson(int(s.sum()), len(s))
        per_call = [float(r["infer_ms_total"]) / max(float(r["n_decisions"]), 1) for r in ep[a].values()]
        row += [f"**{100 * s.mean():.1f}** [{100 * lo:.0f}-{100 * hi:.0f}]", f"{np.median(per_call):.0f}"]
        rows.append(row)
        rep.setdefault("success", {})[a] = float(s.mean())
        rep.setdefault("infer_ms_median", {})[a] = float(np.median(per_call))
    md += [
        "## 1. Success rate (%) and model time per call",
        "",
        table(
            rows, ["arm", "episodes"] + TRACKS + ["all its episodes [95% CI]", "infer ms / call (median over episodes)"]
        ),
        "",
        "Arms with fewer than 2460 episodes cover only some tracks: compare them through section 2, not through "
        "the last column. Latency is measured under concurrent clients (model time only).",
        "",
    ]

    cols = [
        "comparison",
        "diff (pp)",
        "95% CI",
        "only A succeeds",
        "only B succeeds",
        "p McNemar",
        "p Holm",
        "verdict",
        "n",
        "tracks",
    ]

    def tab(cs):
        return table([fmt_cmp(c) + [c["n"], " ".join(c["tracks"])] for c in cs], cols)

    e1, fol, swp, oth = family(ep, EXP1), family(ep, FOLLOW), family(ep, SWEEP), family(ep, OTHER)
    rep.update(exp1=e1, follow_up=fol, sweep=swp, other=oth)
    md += [
        "## 2. Paired comparisons (bootstrap stratified by track x task)",
        "",
        "**Experiment 1 (primary)**",
        "",
        tab(e1),
        "",
    ]
    if fol:
        md += ["**M1 (one-sample server) and M3 (small-N medoid)**", "", tab(fol), ""]
    if swp:
        md += ["**M2 (noise-scale sweep)**", "", tab(swp), ""]
    md += ["**Other**", "", tab(oth), ""]

    by = {(c["a"], c["b"]): c for c in e1 + fol}
    rep["verdict"] = {}
    md += ["## 3. Pre-set criteria", ""]
    for c in ("cold50_h8", "cold0_h8"):
        if (c, "sample0_h8") in by and (c, "medoid_h8") in by:
            a, b = by[(c, "sample0_h8")], by[(c, "medoid_h8")]
            rep["verdict"][c] = verdict_exp1(a, b)
            md.append(
                f"- **{c}: {rep['verdict'][c]}** (vs sample0_h8 {a['diff_pp']:+.1f} pp [{a['ci95_pp'][0]:+.1f}, "
                f"{a['ci95_pp'][1]:+.1f}]; vs medoid_h8 {b['diff_pp']:+.1f} pp [{b['ci95_pp'][0]:+.1f}, {b['ci95_pp'][1]:+.1f}])"
            )
    for name, key in (
        ("M1 cold50n1_h8 vs cold50_h8", ("cold50n1_h8", "cold50_h8")),
        ("M3 medoidn5_h8 vs medoid_h8", ("medoidn5_h8", "medoid_h8")),
    ):
        if key in by:
            c = by[key]
            rep["verdict"][key[0]] = "PASS" if c["diff_pp"] >= -2 else "FAIL"
            md.append(
                f"- **{name}: {rep['verdict'][key[0]]}** ({c['diff_pp']:+.1f} pp [{c['ci95_pp'][0]:+.1f}, "
                f"{c['ci95_pp'][1]:+.1f}], n = {c['n']}; criterion: not more than 2 pp below)"
            )
    md.append("")

    # 4. noise-scale curve on the tracks every scale has
    scale = [("sample0_h8", 1.0), ("cold75_h8", 0.75), ("cold50_h8", 0.5), ("cold25_h8", 0.25), ("cold0_h8", 0.0)]
    have = [(a, s) for a, s in scale if a in ep]
    if len(have) > 3:
        keys = sorted(set.intersection(*(set(ep[a]) for a, _ in have)))
        rows = []
        for a, s in have:
            v = np.array([int(ep[a][k]["success"]) for k in keys])
            lo, hi = wilson(int(v.sum()), len(v))
            rows.append([f"{s:.2f}", a, f"{100 * v.mean():.1f} [{100 * lo:.0f}-{100 * hi:.0f}]"])
        md += [
            f"## 4. Success vs noise scale ({len(keys)} matched episodes; tracks {' '.join(sorted({k[0] for k in keys}))})",
            "",
            table(rows, ["noise scale", "arm", "success % [95% CI]"]),
            "",
        ]
        rep["scale_curve"] = {a: float(np.mean([int(ep[a][k]["success"]) for k in keys])) for a, _ in have}

    # 5. efficiency
    rows = []
    for a in arms:
        rs = list(ep[a].values())
        steps = [int(r["end_step"]) for r in rs if r["success"] == "1"]
        rows.append(
            [
                a,
                f"{np.mean([float(r['n_decisions']) for r in rs]):.1f}",
                f"{np.mean(steps):.0f}" if steps else "-",
                f"{np.mean([float(r['progress_score']) for r in rs]):.3f}",
                f"{np.mean([float(r['intention_score']) for r in rs]):.3f}",
                sum(1 for r in rs if r["error"]),
            ]
        )
    md += [
        "## 5. Efficiency (own episodes)",
        "",
        table(
            rows, ["arm", "decisions/episode", "steps to success", "progress score", "intention score", "sim errors"]
        ),
        "",
    ]
    (run / "REPORT_COLD.md").write_text("\n".join(md) + "\n")
    (run / "report_cold.json").write_text(json.dumps(rep, indent=1))
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "outputs/vlabench/full"))
