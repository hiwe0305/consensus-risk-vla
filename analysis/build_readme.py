#!/usr/bin/env python3
"""Rewrite the AUTO sections of docs/PROJECT_STATUS.md from the per-episode CSVs and results/experiments.json.

    python3 analysis/build_readme.py            # rewrite docs/PROJECT_STATUS.md in place
    python3 analysis/build_readme.py --check    # print the sections, do not write

Every number in an AUTO section is recomputed from data on each call, so the status page never holds a hand-copied result.
Sections are delimited by <!-- AUTO:NAME --> ... <!-- /AUTO:NAME --> markers; text outside them is never touched.
Live cluster state comes from results/cluster_status.json (written by tools/cluster/sync_results.sh), if present.

Statistics (same as the per-benchmark reports): paired on the episode keys both arms share; 95% CI from a bootstrap
stratified by (track x task) / (suite x task) / task, 2000 resamples with a fixed seed (deterministic output); McNemar
exact p. A comparison whose arms are not complete is marked provisional.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VLA_TRACKS = ["T1", "T2", "T3", "T4", "T6"]
LIB_SUITES = ["libero_10", "libero_10_object", "libero_10_env"]
N_BOOT = 2000


# ---------------------------------------------------------------- data
def _rows(pattern):
    for f in sorted(glob.glob(str(ROOT / pattern))):
        with open(f, newline="") as fh:
            for r in csv.DictReader(fh):
                if None not in r.values():
                    yield f, r


def _succ(v) -> int:
    return 1 if str(v).strip().lower() in ("1", "1.0", "true") else 0


def load_arm(run: dict, arm: str) -> dict:
    """{key: success}; key[0] is the stratum prefix (track / suite), key[1] the task."""
    root, bench, out = run["root"], run["benchmark"], {}
    if bench == "vlabench":
        for tr in VLA_TRACKS:
            for _, r in _rows(f"{root}/{tr}/{arm}/*/episodes.csv"):
                out[(tr, r["task"], int(r["episode"]))] = _succ(r["success"])
    elif bench == "libero":
        for s in LIB_SUITES:
            for _, r in _rows(f"{root}/{s}/{arm}/episodes.csv"):
                out[(s, str(r["task_id"]), int(r["trial_id"]))] = _succ(r["success"])
    elif bench == "robocasa":
        for _, r in _rows(f"{root}/{arm}/*/episodes.csv"):
            out[("all", r["task"], int(r["trial"]))] = _succ(r["success"])
    return out


class Data:
    def __init__(self, reg):
        self.reg, self.cache = reg, {}

    def get(self, arm_id: str) -> dict:
        if arm_id not in self.cache:
            run, arm = arm_id.split(":", 1)
            self.cache[arm_id] = load_arm(self.reg["runs"][run], arm)
        return self.cache[arm_id]

    def expected(self, arm_id: str, spec) -> dict:
        """{track: expected episodes} for an arm of a planned experiment."""
        if isinstance(spec, dict):
            return spec
        e = self.reg["expected_per_arm"][spec]
        return e if isinstance(e, dict) else {"all": e}


def apply_filter(keys, flt):
    if not flt:
        return keys
    out = []
    for k in keys:
        if "tracks" in flt and k[0] not in flt["tracks"]:
            continue
        if "suites" in flt and k[0] not in flt["suites"]:
            continue
        if "tasks" in flt and k[1] not in flt["tasks"]:
            continue
        if "exclude_tasks" in flt and k[1] in flt["exclude_tasks"]:
            continue
        if "trial_lt" in flt and k[2] >= flt["trial_lt"]:  # keep a finished comparison on its registered trials
            continue
        out.append(k)
    return out


def scope_text(flt) -> str:
    return (
        ", ".join(f"{k}: {'/'.join(map(str, v)) if isinstance(v, list) else v}" for k, v in (flt or {}).items())
        or "tất cả"
    )


# ---------------------------------------------------------------- statistics
def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    w = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - w) / d, (c + w) / d


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2**n)


def strat_bootstrap(d, strata, seed=0):
    rng = np.random.default_rng(seed)
    tot = np.zeros(N_BOOT)
    for s in np.unique(strata):
        g = d[strata == s]
        tot += g[rng.integers(0, len(g), size=(N_BOOT, len(g)))].sum(axis=1)
    est = tot / len(d)
    return float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))


def compare(data: Data, a: str, b: str, flt=None):
    A, B = data.get(a), data.get(b)
    keys = apply_filter(sorted(set(A) & set(B)), flt)
    if not keys:
        return None
    x = np.array([A[k] for k in keys])
    y = np.array([B[k] for k in keys])
    strata = np.array([f"{k[0]}/{k[1]}" for k in keys])
    lo, hi = strat_bootstrap(x - y, strata)
    bb = int(((x == 1) & (y == 0)).sum())
    cc = int(((x == 0) & (y == 1)).sum())
    return {
        "n": len(keys),
        "diff": 100 * float(x.mean() - y.mean()),
        "lo": 100 * lo,
        "hi": 100 * hi,
        "p": mcnemar_exact(bb, cc),
        "ra": 100 * float(x.mean()),
        "rb": 100 * float(y.mean()),
    }


def verdict(c, spec):
    t = spec.get("type", "describe")
    d, lo, hi = c["diff"], c["lo"], c["hi"]
    if t == "superior":
        return "ĐẠT" if lo > 0 else ("KÉM HƠN" if hi < 0 else "chưa kết luận")
    if t == "min_gain":
        return "ĐẠT" if d >= spec["min"] and lo > 0 else "KHÔNG ĐẠT"
    if t == "noninferior":
        return "ĐẠT" if d >= spec["margin"] else "KHÔNG ĐẠT"
    if t == "equivalent":
        return "ĐẠT" if abs(d) <= spec["margin"] else "KHÔNG ĐẠT"
    if t == "range":
        return "ĐÚNG dự đoán" if spec["lo"] <= d <= spec["hi"] else "SAI dự đoán"
    if t == "three_way":
        if d >= spec["pass_if_ge"]:
            return spec["pass_label"]
        if d <= spec["fail_if_le"] and hi < 0:
            return spec["fail_label"]
        return "chưa kết luận"
    return "—"


def spec_text(spec):
    t = spec.get("type", "describe")
    return {
        "superior": "CI > 0",
        "min_gain": f"≥ +{spec.get('min')} và CI > 0",
        "noninferior": f"≥ {spec.get('margin')}",
        "equivalent": f"\\|hiệu\\| ≤ {spec.get('margin')}",
        "range": f"{spec.get('lo')} … {spec.get('hi')}",
        "three_way": f"≥ {spec.get('pass_if_ge')} / ≤ {spec.get('fail_if_le')}",
        "describe": "mô tả",
    }.get(t, t)


# ---------------------------------------------------------------- progress
def arm_progress(data: Data, arm_id: str, exp_spec):
    have = data.get(arm_id)
    exp = data.expected(arm_id, exp_spec)
    done = 0
    total = 0
    for tr, n in exp.items():
        total += n
        done += min(n, sum(1 for k in have if tr == "all" or k[0] == tr))
    return done, total


def status_of(exp, data: Data, jobs):
    if exp.get("status") == "done":
        return "xong", None
    prog = [arm_progress(data, a, s) for a, s in exp.get("expected_arms", {}).items()]
    done = sum(p[0] for p in prog)
    total = sum(p[1] for p in prog)
    mine = [j for j in jobs if j.get("name") in exp.get("jobs", [])]
    running = any(j.get("state") in ("RUNNING", "R") for j in mine)
    pending = any(j.get("state") in ("PENDING", "PD") for j in mine)
    if exp.get("latency_file"):
        if (ROOT / exp["latency_file"]).exists():
            return "xong", None
    if total and done >= total:
        return "xong", (done, total)
    if running:
        return "đang chạy", (done, total)
    if pending:
        return "trong hàng đợi", (done, total)
    if done:
        return "dừng giữa chừng", (done, total)
    return {"conditional": "có điều kiện", "planned": "chưa chạy"}.get(exp.get("status"), exp.get("status")), (
        done,
        total,
    )


# ---------------------------------------------------------------- sections
def fmt_pp(c):
    return f"{c['diff']:+.1f} [{c['lo']:+.1f}; {c['hi']:+.1f}]"


def section_status(reg, data, live):
    jobs = live.get("jobs", []) if live else []
    lines = []
    if live:
        st = "kết nối được" if live.get("reachable") else "KHÔNG kết nối được (dùng dữ liệu đã đồng bộ lần trước)"
        q = live.get("quota") or {}
        qs = ""
        if q:
            qs = (
                f" · scratch còn **{q.get('scratch_free_gb', '?')} GB**, {q.get('scratch_files', '?')} / 100 000 file"
                f" · home còn {q.get('home_free_gb', '?')} GB"
            )
        lines.append(f"*Đồng bộ lần cuối: **{live.get('synced_at', '?')}** · cluster CLUSTER: {st}{qs}.*")
    else:
        lines.append("*Chưa đồng bộ với cluster lần nào (`tools/cluster/sync_results.sh`).*")
    lines += ["", "| ID | Thí nghiệm | Trạng thái | Tiến độ (episode) | Job trên cluster |", "|---|---|---|---|---|"]
    for e in reg["experiments"]:
        st, prog = status_of(e, data, jobs)
        p = "—" if not prog or not prog[1] else f"{prog[0]} / {prog[1]} ({100 * prog[0] / prog[1]:.0f}%)"
        js = [j for j in jobs if j.get("name") in e.get("jobs", [])]
        jtxt = "; ".join(
            f"{j['name']} #{j['id']} {j['state']} {j.get('elapsed', '')} {j.get('where', '')}".strip() for j in js
        ) or ("—" if e.get("status") == "done" else "chưa nộp")
        mark = {"xong": "✅", "đang chạy": "🔄", "trong hàng đợi": "⏳", "dừng giữa chừng": "⚠️"}.get(st, "•")
        lines.append(f"| {e['id']} | {e['title']} | {mark} {st} | {p} | {jtxt} |")
    return "\n".join(lines)


def section_testing(reg, data, live):
    jobs = live.get("jobs", []) if live else []
    lines = []
    for e in reg["experiments"]:
        if e.get("status") == "done":
            continue
        st, _ = status_of(e, data, jobs)
        lines += [f"**{e['id']} — {e['title']}** ({st})", "", f"- Câu hỏi: {e['question']}"]
        if e.get("criterion"):
            lines.append(f"- Tiêu chí ghi trước: {e['criterion']}")
        lf = e.get("latency_file")
        if lf and (ROOT / lf).exists():
            lat = json.loads((ROOT / lf).read_text())
            lines.append(
                f"- Kết quả ({lat.get('device', '?')}, trung vị thời gian mô hình): "
                + ", ".join(f"{k}: {v:.1f} ms" for k, v in lat.get("model_ms_median", {}).items())
            )
        lines.append("")
    return "\n".join(lines).rstrip()


def section_comparisons(reg, data, live):
    jobs = live.get("jobs", []) if live else []
    out = []
    for e in reg["experiments"]:
        if not e.get("comparisons"):
            continue
        st, _ = status_of(e, data, jobs)
        rows = []
        for cmpd in e["comparisons"]:
            c = compare(data, cmpd["a"], cmpd["b"], cmpd.get("filter"))
            if c is None:
                continue
            v = verdict(c, cmpd.get("spec", {}))
            if st not in ("xong",):
                v += " (tạm thời)"
            scope = scope_text(cmpd.get("filter"))
            note = f" — {cmpd['note']}" if cmpd.get("note") else ""
            rows.append(
                f"| `{cmpd['a']}` − `{cmpd['b']}` | {scope}{note} | {c['ra']:.1f} / {c['rb']:.1f} | "
                f"**{fmt_pp(c)}** | {c['p']:.3f} | {c['n']} | {spec_text(cmpd.get('spec', {}))} | {v} |"
            )
        if not rows:
            out += [f"**{e['id']} — {e['title']}:** chưa có dữ liệu.", ""]
            continue
        out += [
            f"**{e['id']} — {e['title']}**",
            "",
            "| So sánh (A − B) | Phạm vi | Success A / B (%) | Hiệu, điểm % [CI 95%] | p McNemar | n cặp | Tiêu chí | Kết luận |",
            "|---|---|---|---|---|---|---|---|",
            *rows,
            "",
        ]
    return "\n".join(out).rstrip()


def _rate_row(have, groups, label_order):
    cells = []
    for g in label_order:
        ks = [k for k in have if k[0] == g]
        cells.append(f"{100 * sum(have[k] for k in ks) / len(ks):.1f}" if ks else "—")
    n = len(have)
    k = sum(have.values())
    lo, hi = wilson(k, n)
    return cells, (f"**{100 * k / n:.1f}** [{100 * lo:.0f}–{100 * hi:.0f}]" if n else "—"), n


def section_vlabench(reg, data, live):
    arms = []
    for run in ("v5090", "vclu"):
        for e in reg["experiments"]:
            for a in e.get("arms", []):
                if a.startswith(run + ":") and a not in arms and data.get(a):
                    arms.append(a)
    lines = [
        "| Arm | Phần cứng | T1 | T2 | T3 | T4 | T6 | Gộp [CI 95%] | Episode |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for a in arms:
        run = a.split(":")[0]
        cells, pooled, n = _rate_row(data.get(a), None, VLA_TRACKS)
        lines.append(
            f"| `{a.split(':', 1)[1]}` | {'5090' if run == 'v5090' else 'CLUSTER'} | "
            + " | ".join(cells)
            + f" | {pooled} | {n} |"
        )
    return "\n".join(lines)


def section_libero(reg, data, live):
    arms = list(
        dict.fromkeys(a for e in reg["experiments"] for a in e.get("arms", []) if a.split(":")[0] in ("lib", "libclu"))
    )
    lines = [
        "| Arm | libero_10 (clean) | libero_10_object | libero_10_env | 2 suite nhiễu gộp [CI 95%] |",
        "|---|---|---|---|---|",
    ]
    for a in arms:
        have = data.get(a)
        if not have:
            continue
        cells, _, _ = _rate_row(have, None, LIB_SUITES)
        noisy = {k: v for k, v in have.items() if k[0] != "libero_10"}
        k, n = sum(noisy.values()), len(noisy)
        tail = f"**{100 * k / n:.1f}** [{100 * wilson(k, n)[0]:.0f}–{100 * wilson(k, n)[1]:.0f}]" if n else "—"
        lines.append(f"| `{a}` | " + " | ".join(cells) + f" | {tail} |")
    return "\n".join(lines)


def section_robocasa(reg, data, live):
    arms = [a for e in reg["experiments"] for a in e.get("arms", []) if a.startswith("rc")]
    tasks = sorted({k[1] for a in arms for k in data.get(a)})
    if not tasks:
        return "*Chưa có dữ liệu.*"
    lines = [
        "| Arm | Phần cứng | " + " | ".join(tasks) + " | Gộp [CI 95%] | Episode |",
        "|---|---|" + "---|" * len(tasks) + "---|---|",
    ]
    for a in arms:
        have = data.get(a)
        if not have:
            continue
        cells = []
        for t in tasks:
            ks = [k for k in have if k[1] == t]
            cells.append(f"{sum(have[k] for k in ks)}/{len(ks)}" if ks else "—")
        k, n = sum(have.values()), len(have)
        lo, hi = wilson(k, n)
        hw = "5090" if a.startswith("rc5090") else "CLUSTER"
        lines.append(
            f"| `{a.split(':', 1)[1]}` | {hw} | "
            + " | ".join(cells)
            + f" | **{100 * k / n:.1f}** [{100 * lo:.0f}–{100 * hi:.0f}] | {n} |"
        )
    return "\n".join(lines)


SECTIONS = {
    "STATUS": section_status,
    "TESTING": section_testing,
    "COMPARISONS": section_comparisons,
    "VLABENCH": section_vlabench,
    "LIBERO": section_libero,
    "ROBOCASA": section_robocasa,
}


def render(text: str, reg, data, live) -> str:
    for name, fn in SECTIONS.items():
        pat = re.compile(rf"(<!-- AUTO:{name} -->)\n.*?(<!-- /AUTO:{name} -->)", re.S)  # body may be empty
        if pat.search(text):
            body = fn(reg, data, live)
            text = pat.sub(lambda m: m.group(1) + "\n" + body + "\n" + m.group(2), text)
    return text


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--readme", default=str(ROOT / "docs" / "PROJECT_STATUS.md"))
    ap.add_argument("--registry", default=str(ROOT / "results" / "experiments.json"))
    ap.add_argument("--status", default=str(ROOT / "results" / "cluster_status.json"))
    ap.add_argument(
        "--check", action="store_true", help="print the rendered sections instead of writing the status page"
    )
    args = ap.parse_args(argv)
    reg = json.loads(Path(args.registry).read_text())
    live = json.loads(Path(args.status).read_text()) if Path(args.status).exists() else None
    data = Data(reg)
    if args.check:
        for name, fn in SECTIONS.items():
            print(f"===== {name}\n{fn(reg, data, live)}\n")
        return 0
    old = Path(args.readme).read_text()
    new = render(old, reg, data, live)
    if new != old:
        tmp = Path(args.readme).with_suffix(".md.tmp")
        tmp.write_text(new)
        os.replace(tmp, args.readme)
        print(f"{args.readme} updated")
    else:
        print(f"{args.readme} unchanged")
    return 0


if __name__ == "__main__":
    sys.exit(main())
