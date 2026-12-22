#!/usr/bin/env python3
"""O1 (docs/PLAN_2026-12-07.md section 3): paper figures 2-4 (docs/PAPER_OUTLINE.md section 2), from the risk JSONs and the
per-episode CSVs (build_readme.Data); no hand-copied numbers. Cold-medoid risks use the decoupled estimator
(analysis/coupling_check.py, MEDOID_THEORY 3.2). Success = 9 non-toy VLABench tasks, 5 tracks, cluster (vclu).

  python analysis/paper_figures.py  ->  results/figures/fig{2,3,4,5}_*.{pdf,png} (fig 5: RoboCasa, H1/H2/H2b)
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import build_readme as br  # noqa: E402

CL = ROOT / "results" / "vlabench" / "cluster"
OUT = ROOT / "results" / "figures"
# reference palette (dataviz skill, references/palette.md), categorical slots in fixed order; text in text inks
LABEL_POS = {
    "cold50medoid": (7, 5, "left"),
    "cold75medoid": (9, -3, "left"),
    "cold25medoid": (9, -6, "left"),
    "medoid N=20": (-6, 5, "right"),
    "medoid N=10": (4, -14, "left"),
    "cold50": (6, 4, "left"),
    "medoid N=5": (6, -4, "left"),
}
BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#1a1a1a", "#6b6b6b", "#e6e6e6"


def style(ax):
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)


def success9(data, arm: str):
    """(rate %, 95% half-width, n) of an arm on the 9 non-toy tasks."""
    v = [s for k, s in data.get(arm).items() if k[1] != "select_toy"]
    p = float(np.mean(v))
    n = len(v)
    return 100 * p, 196 * np.sqrt(p * (1 - p) / n), n


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    reg = json.loads((ROOT / "results" / "experiments.json").read_text())
    data = br.Data(reg)
    risk = json.loads((CL / "medoid_risk.json").read_text())["groups"]["other9"]
    cc = json.loads((CL / "coupling_check.json").read_text())
    co = cc["groups"]["other9"]
    fit = json.loads((CL / "law_robustness.json").read_text())["fit_9tasks"]  # unrounded points, as in the text

    # ---- Figure 2: the risk law
    fit_arms = {
        "sample0": ("vclu:sample0_h8", risk["sample0"]),
        "rejrand": ("vclu:rejrand_h8", risk["rejrand"]),
        "medoid N=5": ("vclu:medoidn5_h8", risk["medoid_5"]),
        "cold50": ("vclu:cold50_h8", risk["cold50"]),
        "medoid N=10": ("vclu:medoidn10_h8", risk["medoid_10"]),
        "medoid N=20": ("vclu:medoid_h8", risk["medoid_20"]),
        "cold50medoid": ("vclu:cold50medoid_h8", co["cold50_d3:medoid_decoupled"]),
    }
    m1_arms = {
        "cold25medoid": ("vclu:cold25medoid_h8", co["cold25:medoid_decoupled"]),
        "cold75medoid": ("vclu:cold75medoid_h8", co["cold75:medoid_decoupled"]),
        "cold75": ("vclu:cold75_h8", co["cold75:single"]),
    }
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    style(ax)
    xs = np.linspace(0.66, 1.05, 50)
    ax.plot(xs, fit["intercept"] + fit["slope"] * xs, color=INK2, lw=1.2, ls="--", zorder=1)
    for group, arms, color, marker, lab in (
        (fit_arms, fit_arms, BLUE, "o", "fitted arms (post hoc)"),
        (m1_arms, m1_arms, ORANGE, "D", "M1 arms (predicted before running)"),
    ):
        first = True
        for name, (arm, r) in arms.items():
            y, e, _ = success9(data, arm)
            ax.errorbar(
                r[0],
                y,
                yerr=e,
                xerr=[[r[0] - r[1]], [r[2] - r[0]]],
                fmt=marker,
                ms=6,
                color=color,
                mec="white",
                mew=1.2,
                elinewidth=1,
                capsize=0,
                zorder=3,
                label=lab if first else None,
            )
            first = False
            dx, dy, ha = LABEL_POS.get(name, (5, 4, "left"))
            ax.annotate(name, (r[0], y), xytext=(dx, dy), textcoords="offset points", fontsize=7, color=INK, ha=ha)
    y, e, _ = success9(data, "vclu:mean_h8")
    r = risk["mean"]
    ax.errorbar(
        r[0],
        y,
        yerr=e,
        fmt="s",
        ms=6,
        mfc="white",
        mec=INK2,
        color=INK2,
        elinewidth=1,
        zorder=3,
        label="mean of 20 chunks (not a sample)",
    )
    ax.annotate("mean", (r[0], y), xytext=(5, -9), textcoords="offset points", fontsize=7, color=INK)
    ax.set_xlabel("held-out risk of the executed chunk, $R_{rel}$", fontsize=9, color=INK)
    ax.set_ylabel("success, 9 tasks (%)", fontsize=9, color=INK)
    ax.set_title(
        f"success ≈ {fit['intercept']:.1f} − {-fit['slope']:.1f} $R_{{rel}}$  (r = {fit['r']:.3f})",
        fontsize=9,
        color=INK,
        loc="left",
    )
    ax.legend(fontsize=7, frameon=False, loc="upper right")
    save(fig, "fig2_law")

    # ---- Figure 2b: the two limits of the calibration. (a) beyond the fitted range: rank17 (M2) and rank18 (M3-A), risk
    # at the D3 probe like the fitted arms; (b) at equal risk: KeyStone (K1) against the medoid of 5, all risks at the
    # SAME probe (K1 probe, analysis/matched_risk.py), since probe-to-probe offsets are as large as the contrast
    rk = json.loads((CL / "rank_risk.json").read_text())["groups"]["other9"]
    mk = json.loads((CL / "matched_risk.json").read_text())
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.0), gridspec_kw={"width_ratios": [1.55, 1]})
    style(a)
    style(b)
    lo, hi = min(v[1][0] for v in fit_arms.values()), max(v[1][0] for v in fit_arms.values())
    line = lambda x: fit["intercept"] + fit["slope"] * x
    xin, xout = np.linspace(lo, hi, 20), np.linspace(hi, 1.6, 30)
    for ax in (a, b):
        ax.plot(xin, line(xin), color=INK2, lw=1.2, zorder=1)
    a.plot(xout, line(xout), color=INK2, lw=1.2, ls=":", zorder=1)
    a.axvspan(lo, hi, color=GRID, alpha=0.5, lw=0, zorder=0)
    a.annotate("fitted range", (lo + 0.01, 8), fontsize=7, color=INK2)
    first = True
    for name, (arm, r) in fit_arms.items():
        y, e, _ = success9(data, arm)
        a.errorbar(
            r[0],
            y,
            yerr=e,
            fmt="o",
            ms=5,
            color=BLUE,
            mec="white",
            mew=1,
            elinewidth=1,
            zorder=3,
            label="fitted arms" if first else None,
        )
        first = False
    first = True
    for name, arm, k in (("rank 17", "vclu:rank17_h8", 17), ("rank 18", "vclu:rank18_h8", 18)):
        y, e, _ = success9(data, arm)
        r = (rk["R_rel"][k], rk["ci_lo"][k], rk["ci_hi"][k])
        a.errorbar(
            r[0],
            y,
            yerr=e,
            xerr=[[r[0] - r[1]], [r[2] - r[0]]],
            fmt="D",
            ms=6,
            color=ORANGE,
            mec="white",
            mew=1.2,
            elinewidth=1,
            zorder=3,
            label="predicted before running" if first else None,
        )
        a.plot([r[0]], [line(r[0])], marker="_", ms=10, mew=1.5, color=ORANGE, zorder=2)
        a.annotate(name, (r[0], y), xytext=(6, 4), textcoords="offset points", fontsize=7, color=INK)
        first = False
    a.annotate(
        "linear prediction",
        (rk["R_rel"][18], line(rk["R_rel"][18])),
        xytext=(-8, -11),
        textcoords="offset points",
        fontsize=7,
        color=INK2,
        ha="right",
    )
    a.set_xlabel("held-out risk $R_{rel}$ (D3 probe)", fontsize=9, color=INK)
    a.set_ylabel("success, 9 tasks (%)", fontsize=9, color=INK)
    a.set_title("(a) beyond the fitted range", fontsize=9, color=INK, loc="left")
    a.legend(fontsize=7, frameon=False, loc="upper right")
    R = mk["R_rel_K1_probe"]
    for name, arm, key, color, marker in (
        ("medoid N=20", "vclu:medoid_h8", "medoid", BLUE, "o"),
        ("medoid N=5", "vclu:medoidn5_h8", "medoidn5", BLUE, "o"),
        ("KeyStone", "vclu:keystone_h8", "keystone", ORANGE, "D"),
    ):
        y, e, _ = success9(data, arm)
        b.errorbar(R[key], y, yerr=e, fmt=marker, ms=6, color=color, mec="white", mew=1.2, elinewidth=1, zorder=3)
        b.annotate(
            name,
            (R[key], y),
            xytext=(7, -3 if key != "medoidn5" else 3),
            textcoords="offset points",
            fontsize=7,
            color=INK,
        )
    b.set_xlim(0.71, 0.86)
    b.set_xlabel("held-out risk $R_{rel}$ (K1 probe)", fontsize=9, color=INK)
    b.set_title("(b) at equal risk", fontsize=9, color=INK, loc="left")
    fig.tight_layout()
    save(fig, "fig2b_limits")

    # ---- Figure 3: saturation in N (two panels, one axis each)
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.8))
    style(a)
    style(b)
    ns = [
        3,
        5,
        10,
        20,
        30,
    ]  # N = 2 omitted: with two samples both have the same empirical risk and the medoid is pool[0]
    r = [risk[f"medoid_{n}"] for n in ns]
    a.errorbar(
        ns,
        [v[0] for v in r],
        yerr=[[v[0] - v[1] for v in r], [v[2] - v[0] for v in r]],
        fmt="o",
        ms=5,
        color=BLUE,
        mec="white",
        mew=1,
        elinewidth=1,
    )
    nn = np.linspace(2, 40, 100)
    a.plot(nn, 0.675 + 0.343 * nn**-0.61, color=INK2, ls="--", lw=1.2)
    a.set_xlabel("N (samples; N = 2 is degenerate, omitted)", fontsize=9, color=INK)
    a.set_ylabel("$R_{rel}$ of the medoid", fontsize=9, color=INK)
    a.set_title("(a) risk: 0.675 + 0.343 $N^{-0.61}$", fontsize=9, color=INK, loc="left")
    pts = [
        (1, "vclu:sample0_h8"),
        (5, "vclu:medoidn5_h8"),
        (10, "vclu:medoidn10_h8"),
        (20, "vclu:medoid_h8"),
        (40, "vclu:medoidn40_h8"),
    ]
    ys = [success9(data, arm) for _, arm in pts]
    b.errorbar(
        [p[0] for p in pts],
        [y[0] for y in ys],
        yerr=[y[1] for y in ys],
        fmt="o-",
        ms=5,
        lw=1.5,
        color=BLUE,
        mec="white",
        mew=1,
        elinewidth=1,
    )
    b.set_xscale("log")
    b.set_xticks([1, 5, 10, 20, 40])
    b.set_xticklabels(["1", "5", "10", "20", "40"])
    b.set_xlabel("N (samples; N = 1 is sample0)", fontsize=9, color=INK)
    b.set_ylabel("success, 9 tasks (%)", fontsize=9, color=INK)
    b.set_title("(b) closed-loop success", fontsize=9, color=INK, loc="left")
    fig.tight_layout()
    save(fig, "fig3_n")

    # ---- Figure 4: temperature, one sample vs the medoid of 20
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.8))
    style(a)
    style(b)
    s = [0.25, 0.5, 0.75, 1.0]
    single_r = [co["cold25:single"][0], co["cold50:single"][0], co["cold75:single"][0], risk["sample0"][0]]
    med_r = [
        co["cold25:medoid_decoupled"][0],
        co["cold50:medoid_decoupled"][0],
        co["cold75:medoid_decoupled"][0],
        risk["medoid_20"][0],
    ]
    for series, color, marker, lab in ((single_r, ORANGE, "D", "one sample"), (med_r, BLUE, "o", "medoid of 20")):
        a.plot(s, series, marker=marker, ms=5, lw=1.5, color=color, mec="white", mew=1, label=lab)
    a.set_xlabel("noise scale s", fontsize=9, color=INK)
    a.set_ylabel("$R_{rel}$", fontsize=9, color=INK)
    a.set_title("(a) risk", fontsize=9, color=INK, loc="left")
    a.legend(fontsize=7, frameon=False)
    single_arm = {0.25: "vclu:cold25_h8", 0.5: "vclu:cold50_h8", 0.75: "vclu:cold75_h8", 1.0: "vclu:sample0_h8"}
    med_arm = {
        0.25: "vclu:cold25medoid_h8",
        0.5: "vclu:cold50medoid_h8",
        0.75: "vclu:cold75medoid_h8",
        1.0: "vclu:medoid_h8",
    }
    for arms, color, marker, lab in ((single_arm, ORANGE, "D", "one sample"), (med_arm, BLUE, "o", "medoid of 20")):
        got = [(k, success9(data, v)) for k, v in arms.items() if success9(data, v)[2] >= 2000]  # full 9-task arms only
        b.errorbar(
            [g[0] for g in got],
            [g[1][0] for g in got],
            yerr=[g[1][1] for g in got],
            fmt=marker + "-",
            ms=5,
            lw=1.5,
            color=color,
            mec="white",
            mew=1,
            elinewidth=1,
            label=lab,
        )
    b.set_xlabel("noise scale s", fontsize=9, color=INK)
    b.set_ylabel("success, 9 tasks (%)", fontsize=9, color=INK)
    b.set_title("(b) closed-loop success", fontsize=9, color=INK, loc="left")
    b.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    save(fig, "fig4_temperature")

    # ---- Figure 5: RoboCasa, motion shrinkage of the medoid and its repair (H1, H2, H2b)
    mot = json.loads((ROOT / "results" / "robocasa" / "cluster" / "H1_motion.json").read_text())["path_ratio"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.8))
    style(a)
    style(b)
    hs = [50, 25]
    arms5 = (
        ("fixed", "fixed_{h}", INK2, "s"),
        ("medoid", "medoid_h{h}", BLUE, "o"),
        ("amplitude-preserving medoid", "ampmedoid_h{h}", ORANGE, "D"),
    )
    for i, (lab, pat, color, marker) in enumerate(arms5):
        xs = np.arange(len(hs)) + (i - 1) * 0.18
        if lab != "fixed":
            pr = [mot[f"robocasa:{pat.format(h=h)}"]["all"] for h in hs]
            a.errorbar(
                xs,
                [p[0] for p in pr],
                yerr=[[p[0] - p[1] for p in pr], [p[2] - p[0] for p in pr]],
                fmt=marker,
                ms=6,
                color=color,
                mec="white",
                mew=1,
                elinewidth=1,
                label=lab,
            )
        ys = []
        for h in hs:
            v = list(data.get(f"rcclu:{pat.format(h=h)}").values())
            p = float(np.mean(v))
            ys.append((100 * p, 196 * np.sqrt(p * (1 - p) / len(v))))
        b.errorbar(
            xs,
            [y[0] for y in ys],
            yerr=[y[1] for y in ys],
            fmt=marker,
            ms=6,
            color=color,
            mec="white",
            mew=1,
            elinewidth=1,
            label=lab,
        )
    a.axhline(1.0, color=INK2, lw=0.8, ls="--")
    for ax in (a, b):
        ax.set_xticks(range(len(hs)))
        ax.set_xticklabels([f"h = {h}" for h in hs])
        ax.set_xlim(-0.6, 1.6)
    a.set_ylabel("path ratio (executed / mean of 20)", fontsize=9, color=INK)
    a.set_title("(a) motion of the selected chunk", fontsize=9, color=INK, loc="left")
    a.legend(fontsize=7, frameon=False)
    b.set_ylabel("success, 5 tasks (%)", fontsize=9, color=INK)
    b.set_title("(b) closed-loop success", fontsize=9, color=INK, loc="left")
    b.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    save(fig, "fig5_robocasa")
    print("wrote", ", ".join(sorted(p.name for p in OUT.glob("fig*.pdf"))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
