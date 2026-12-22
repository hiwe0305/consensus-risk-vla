#!/usr/bin/env python3
"""L2 analysis: LIBERO-10 clean (public LIBERO, pi05_libero), h = 8, 50 trials x 10 tasks per arm
(results/experiments.json, experiment L2; plan in docs/RESEARCH_PROGRAM.md).

1. Descriptive (registered as "describe"): success per arm and per task (Wilson CI); the registered comparisons
   medoid - sample0, cold50 - medoid, rejrand - medoid, mean - medoid, paired on (task, trial) (same init state),
   95% CI by bootstrap stratified by task (analysis/build_readme.py, 2000 resamples, seed 0), exact McNemar p;
   steps to success on the pairs both arms solve.
2. Pre-registered D1 test (d1_rule): D1 per LIBERO task from the medoid_h8 state banks (analysis/multimodality.py,
   sha1 checked against the registration), tau and validity V from results/vlabench/cluster/D1_calibration.json
   (VLABench only, analysis/d1_calibrate.py). Without that file H1-H3 are reported as waiting, never with another tau.

Reads <root>/libero_10/<arm>/episodes.csv (merged), else its shards (a run still in progress).
Writes results/libero/cluster/L2_analysis.json and L2_analysis.md; TRACKER.md shows the summary.

  python analysis/libero_l2.py
  python analysis/libero_l2.py --root /path/to/outputs/libero/cluster --bank-root /path   # e.g. a preview copy
"""

from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import re
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from build_readme import N_BOOT, mcnemar_exact, strat_bootstrap, wilson  # noqa: E402

SUITE, TRIALS, N_TASKS = "libero_10", 50, 10
ARMS = ["sample0_h8", "medoid_h8", "rejrand_h8", "mean_h8", "cold50_h8"]
OUT_DIR = ROOT / "results" / "libero" / "cluster"
CALIB = ROOT / "results" / "vlabench" / "cluster" / "D1_calibration.json"
D1_CACHE = OUT_DIR / "L2_d1.json"


# ---------------------------------------------------------------- data
def load_arm(root: Path, arm: str):
    """{(task_id, trial): (success, end_step)} and {task_id: short task name}."""
    d = root / SUITE / arm
    files = (
        [d / "episodes.csv"]
        if (d / "episodes.csv").exists()
        else sorted(glob.glob(str(d / "shards" / "*" / "episodes.csv")))
    )
    eps, names = {}, {}
    for f in files:
        with open(f, newline="") as h:
            for r in csv.DictReader(h):
                if None in r.values() or not r.get("success"):
                    continue
                k = (int(r["task_id"]), int(r["trial_id"]))
                eps.setdefault(k, (int(float(r["success"])), int(float(r["end_step"]))))
                names[k[0]] = r["task_name"]
    return eps, names


def short_name(n: str) -> str:
    return re.sub(r"^[A-Z_]+SCENE\d+_", "", n).replace("_", " ")[:48]


def boot_tasks(x: np.ndarray, tasks: np.ndarray, stat, seed=0):
    """Bootstrap of stat(x_resampled, tasks) resampling trials within each task."""
    rng = np.random.default_rng(seed)
    out = []
    groups = {t: np.flatnonzero(tasks == t) for t in np.unique(tasks)}
    for _ in range(N_BOOT):
        idx = np.concatenate([g[rng.integers(0, len(g), len(g))] for g in groups.values()])
        out.append(stat(idx))
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def spearman(a, b) -> float:
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


# ---------------------------------------------------------------- analysis
def compare(A: dict, B: dict):
    keys = sorted(set(A) & set(B))
    if not keys:
        return None
    x = np.array([A[k][0] for k in keys])
    y = np.array([B[k][0] for k in keys])
    strata = np.array([k[0] for k in keys])
    lo, hi = strat_bootstrap(x - y, strata)
    b = int(((x == 1) & (y == 0)).sum())
    c = int(((x == 0) & (y == 1)).sum())
    both = [k for k in keys if A[k][0] and B[k][0]]
    steps = (float(np.mean([A[k][1] for k in both])), float(np.mean([B[k][1] for k in both]))) if both else (None, None)
    per_task = {t: 100 * float(x[strata == t].mean() - y[strata == t].mean()) for t in np.unique(strata)}
    return {
        "n": len(keys),
        "diff": 100 * float(x.mean() - y.mean()),
        "lo": 100 * lo,
        "hi": 100 * hi,
        "p": mcnemar_exact(b, c),
        "a_only": b,
        "b_only": c,
        "steps_both": steps,
        "n_both": len(both),
        "per_task": {int(t): v for t, v in per_task.items()},
    }


def d1_libero(bank_root: Path, rule: dict, force: bool):
    """D1 per LIBERO task from medoid_h8's banks; cached (computing takes minutes). None until all 500 banks exist."""
    import multimodality as mm

    code = ROOT / rule["code"]
    sha_ok = hashlib.sha1(code.read_bytes()).hexdigest() == rule["code_sha1"]
    paths = mm.bank_files(str(bank_root / SUITE / "medoid_h8"))
    if len(paths) < TRIALS * N_TASKS and not force:
        return {"files": len(paths), "complete": False, "code_sha1_ok": sha_ok}
    if D1_CACHE.exists():
        c = json.loads(D1_CACHE.read_text())
        if c.get("files") == len(paths) and c.get("code_sha1_ok") == sha_ok:
            c["D1"] = {int(k): v for k, v in c["D1"].items()}
            return c
    tasks = mm.run(paths, "libero_delta", 20)
    res = {
        "files": len(paths),
        "complete": len(paths) >= TRIALS * N_TASKS,
        "code_sha1_ok": sha_ok,
        "D1": {int(t.removeprefix("task")): v["D1"] for t, v in tasks.items()},
    }
    if res["complete"]:
        D1_CACHE.write_text(json.dumps(res, indent=1) + "\n")
    return res


def d1_test(arms: dict, d1: dict, calib: dict | None):
    """The registered H1-H3. Returns a dict with a status and, when testable, the numbers."""
    if not d1.get("complete"):
        return {"status": f"chờ state bank của medoid_h8 ({d1.get('files', 0)}/500)"}
    if not d1.get("code_sha1_ok"):
        return {"status": "multimodality.py khác bản đã đăng ký: không kiểm định"}
    if calib is None:
        return {"status": "chờ τ từ VLABench C0 (analysis/d1_calibrate.py chưa có đủ 10 task)"}
    if not calib["V"]:
        return {
            "status": "V không đạt trên VLABench: phép thử L2 KHÔNG có thông tin (bằng chứng chống P5)",
            "tau": calib["tau"],
            "V": False,
        }
    tau = calib["tau"]
    D1 = d1["D1"]
    multi = sorted(t for t, v in D1.items() if v >= tau)
    uni = sorted(t for t in D1 if t not in multi)
    med, cold, mean = arms["medoid_h8"], arms["cold50_h8"], arms["mean_h8"]
    keys = sorted(set(med) & set(cold))
    if len(keys) < TRIALS * N_TASKS:
        return {"status": f"chờ cold50_h8 ({len(keys)}/500 cặp)", "tau": tau, "multi": multi, "uni": uni}
    tasks = np.array([k[0] for k in keys])
    g = np.array([med[k][0] - cold[k][0] for k in keys], float)
    out = {"status": "đủ dữ liệu", "tau": tau, "V": True, "multi": multi, "uni": uni, "D1": D1}
    if multi and uni:
        im, iu = np.isin(tasks, multi), np.isin(tasks, uni)
        dd = lambda idx: 100 * (g[idx][im[idx]].mean() - g[idx][iu[idx]].mean())
        est = dd(np.arange(len(g)))
        lo, hi = boot_tasks(g, tasks, dd)
        out["H1"] = {
            "form": "chênh (medoid − cold50) đa mode − đơn mode ≥ +5, CI > 0",
            "est": est,
            "lo": lo,
            "hi": hi,
            "verdict": "ĐÚNG dự đoán" if est >= 5 and lo > 0 else "SAI dự đoán",
        }
    elif not multi:
        est = 100 * g.mean()
        out["H1"] = {
            "form": "không task nào đa mode: medoid − cold50 gộp ∈ [−3, +3]",
            "est": est,
            "verdict": "ĐÚNG dự đoán" if -3 <= est <= 3 else "SAI dự đoán",
        }
    else:
        out["H1"] = {"form": "mọi task đều đa mode: không có nhóm đơn mode để so", "verdict": "không xác định"}
    per_task = {t: 100 * g[tasks == t].mean() for t in sorted(D1)}
    xs = np.array([D1[t] for t in sorted(D1)])
    rho = spearman(xs, np.array([per_task[t] for t in sorted(D1)]))
    tl = sorted(D1)

    def rho_b(idx):
        gt = [g[idx][tasks[idx] == t].mean() for t in tl]
        return spearman(xs, np.array(gt))

    lo, hi = boot_tasks(g, tasks, rho_b)
    out["H2"] = {"form": "Spearman ρ(D1, medoid − cold50) > 0 trên 10 task (mô tả)", "rho": rho, "lo": lo, "hi": hi}
    mk = sorted(set(med) & set(mean))
    if multi and uni and len(mk) >= TRIALS * N_TASKS:
        h = {}
        for name, grp in (("multi", multi), ("uni", uni)):
            ks = [k for k in mk if k[0] in grp]
            h[name] = 100 * float(np.mean([mean[k][0] - med[k][0] for k in ks]))
        ok = h["multi"] <= -5 and abs(h["uni"]) <= 3
        out["H3"] = {
            "form": "mean − medoid ≤ −5 (đa mode), |…| ≤ 3 (đơn mode)",
            **h,
            "verdict": "ĐÚNG dự đoán" if ok else "SAI dự đoán",
        }
    else:
        out["H3"] = {
            "form": "cần ≥ 1 task mỗi nhóm và mean_h8 đủ 500",
            "verdict": "không áp dụng" if not (multi and uni) else "chờ",
        }
    return out


# ---------------------------------------------------------------- report
def render(arms, names, comps, d1, test) -> tuple[str, list]:
    L = [
        "# L2: LIBERO-10 chuẩn trên cluster (π0.5 `pi05_libero`, h = 8, N = 20)",
        "",
        "Tự sinh bởi `analysis/libero_l2.py` từ episode CSV; đừng sửa tay. Tiêu chí đã đăng ký trước: "
        "`results/experiments.json`, thí nghiệm L2. Ghép cặp theo (task, trial) (cùng init state); CI 95% bootstrap "
        "phân tầng theo task; p McNemar chính xác.",
        "",
        "## Tỷ lệ thành công",
        "",
        "| Arm | Episode | Thành công [CI 95%] | Trạng thái |",
        "|---|---|---|---|",
    ]
    for a in ARMS:
        v = arms[a]
        if not v:
            L.append(f"| `{a}` | 0 | — | chưa chạy |")
            continue
        k = sum(s for s, _ in v.values())
        lo, hi = wilson(k, len(v))
        L.append(
            f"| `{a}` | {len(v)} | **{100 * k / len(v):.1f}** [{100 * lo:.1f}–{100 * hi:.1f}] | "
            f"{'đủ' if len(v) >= TRIALS * N_TASKS else 'đang chạy, tạm thời'} |"
        )
    have = [a for a in ARMS if arms[a]]
    L += [
        "",
        "## Theo task (% thành công)",
        "",
        "| Task | " + " | ".join(a.removesuffix("_h8") for a in have) + " |",
        "|---|" + "---|" * len(have),
    ]
    for t in range(N_TASKS):
        cells = []
        for a in have:
            ks = [s for (tt, _), (s, _) in arms[a].items() if tt == t]
            cells.append(f"{100 * np.mean(ks):.0f}" + ("" if len(ks) >= TRIALS else f" ({len(ks)})") if ks else "—")
        L.append(f"| {t} {short_name(names.get(t, ''))} | " + " | ".join(cells) + " |")
    L += [
        "",
        "## So sánh đã đăng ký (mô tả)",
        "",
        "| So sánh | Cặp | Hiệu (điểm %) [CI 95%] | Chỉ A / chỉ B thắng | p McNemar | Bước tới thành công A / B |",
        "|---|---|---|---|---|---|",
    ]
    summary = []
    for (a, b), c in comps.items():
        tag = f"{a.removesuffix('_h8')} − {b.removesuffix('_h8')}"
        if c is None:
            L.append(f"| {tag} | 0 | — | — | — | — |")
            continue
        prov = "" if c["n"] >= TRIALS * N_TASKS else " (tạm thời)"
        st = f"{c['steps_both'][0]:.0f} / {c['steps_both'][1]:.0f}" if c["n_both"] else "—"
        L.append(
            f"| {tag}{prov} | {c['n']} | **{c['diff']:+.1f}** [{c['lo']:+.1f}; {c['hi']:+.1f}] | {c['a_only']} / {c['b_only']} | "
            f"{c['p']:.3g} | {st} |"
        )
        summary.append(
            f"{tag}: {c['diff']:+.1f} điểm % [{c['lo']:+.1f}; {c['hi']:+.1f}], p = {c['p']:.2g}, {c['n']} cặp{prov}"
        )
    if comps:
        L += [
            "",
            "Hiệu theo task (điểm %, 50 cặp mỗi task):",
            "",
            "| So sánh | " + " | ".join(str(t) for t in range(N_TASKS)) + " |",
            "|---|" + "---|" * N_TASKS,
        ]
        for (a, b), c in comps.items():
            if c:
                L.append(
                    f"| {a.removesuffix('_h8')} − {b.removesuffix('_h8')} | "
                    + " | ".join(f"{c['per_task'][t]:+.0f}" if t in c["per_task"] else "—" for t in range(N_TASKS))
                    + " |"
                )
    L += ["", "## Phép thử D1 đã đăng ký (H1–H3)", ""]
    if d1.get("D1"):
        L += [
            "D1 theo task (tỷ lệ quyết định đa mode, từ state bank của medoid_h8): "
            + ", ".join(f"{t}: {v:.2f}" for t, v in sorted(d1["D1"].items())),
            "",
        ]
    L.append(f"Trạng thái: **{test['status']}**.")
    if "tau" in test:
        L.append(
            f"τ = {test['tau']:.3f} (hiệu chỉnh trên VLABench C0)."
            + (f" Đa mode: {test.get('multi')}; đơn mode: {test.get('uni')}." if "multi" in test else "")
        )
    for h in ("H1", "H2", "H3"):
        if h in test:
            x = test[h]
            nums = ""
            if "est" in x:
                nums = f" ước lượng {x['est']:+.1f}" + (f" [{x['lo']:+.1f}; {x['hi']:+.1f}]" if "lo" in x else "")
            if "rho" in x:
                nums = f" ρ = {x['rho']:+.2f} [{x['lo']:+.2f}; {x['hi']:+.2f}]"
            if "multi" in x and h == "H3":
                nums = f" đa mode {x['multi']:+.1f}, đơn mode {x['uni']:+.1f}"
            L.append(f"- **{h}** ({x['form']}):{nums} → {x.get('verdict', 'mô tả')}")
            summary.append(f"{h}: {x.get('verdict', 'mô tả')}{nums}")
    if "H1" not in test:
        summary.append(f"H1–H3: {test['status']}")
    return "\n".join(L) + "\n", summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(OUT_DIR))
    ap.add_argument("--bank-root", default=str(ROOT / "data" / "cluster" / "libero"))
    ap.add_argument("--force-d1", action="store_true", help="compute D1 on whatever banks exist (preview, not cached)")
    ap.add_argument("--out", default=str(OUT_DIR / "L2_analysis"))
    args = ap.parse_args()
    reg = json.loads((ROOT / "results" / "experiments.json").read_text())
    exp = next(e for e in reg["experiments"] if e["id"] == "L2")
    arms, names = {}, {}
    for a in ARMS:
        arms[a], nm = load_arm(Path(args.root), a)
        names.update(nm)
    if not any(arms.values()):
        print("no L2 episodes yet")
        return 1
    comps = {}
    for c in exp["comparisons"]:
        a, b = c["a"].split(":")[1], c["b"].split(":")[1]
        comps[(a, b)] = compare(arms[a], arms[b]) if arms[a] and arms[b] else None
    d1 = d1_libero(Path(args.bank_root), exp["d1_rule"], args.force_d1)
    calib = json.loads(CALIB.read_text()) if CALIB.exists() else None
    test = d1_test(arms, d1, calib)
    md, summary = render(arms, names, comps, d1, test)
    done = sum(len(v) for v in arms.values())
    res = {
        "episodes": {a: len(v) for a, v in arms.items()},
        "complete": done >= len(ARMS) * TRIALS * N_TASKS,
        "comparisons": {f"{a}-{b}": c for (a, b), c in comps.items()},
        "d1": d1,
        "test": test,
        "summary": summary,
    }
    Path(args.out + ".json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str) + "\n")
    Path(args.out + ".md").write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
