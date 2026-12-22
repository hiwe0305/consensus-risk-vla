#!/usr/bin/env python3
"""A5 (docs/PLAN_2026-12-06.md): the paper's tables, recomputed from the per-episode CSVs with build_readme.compare (no
hand-copied numbers), with Holm adjustment inside each family of docs/PAPER_OUTLINE.md section 3 and a check of every
row against the auto-generated README table (✓ equal, ✗ different, — not in the README).

  python analysis/paper_tables.py   ->  results/paper_tables.md
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
STATUS = ROOT / "docs" / "PROJECT_STATUS.md"  # not in the public repository: the last column is then "—"
OUT = ROOT / "results" / "paper_tables.md"
sys.path.insert(0, str(ROOT / "analysis"))
import build_readme as br  # noqa: E402

TOY = {"exclude_tasks": ["select_toy"]}
FAMILIES = [
    ("Bảng 1 (F-A): adaptive horizon so với h cố định", "from_ids", ["V1", "L1", "R1"]),
    (
        "Bảng 2 (F-B): medoid so với một mẫu, theo benchmark và checkpoint",
        "pairs",
        [
            ("vclu:medoid_h8", "vclu:sample0_h8", None),
            ("vpi0:medoid_h8", "vpi0:sample0_h8", None),
            ("libclu:medoid_h8", "libclu:sample0_h8", {"suites": ["libero_10"]}),
            ("rcclu:medoid_h50", "rcclu:fixed_50", {"trial_lt": 50}),
        ],
    ),
    (
        "Bảng 3 (F-D): cơ chế (VLABench π0.5, cluster)",
        "pairs",
        [
            ("vclu:rejrand_h8", "vclu:medoid_h8", None),
            ("vclu:mean_h8", "vclu:medoid_h8", TOY),
            ("vclu:cold50medoid_h8", "vclu:medoid_h8", TOY),
            ("vclu:medoidn40_h8", "vclu:medoid_h8", None),
        ],
    ),
    ("Bảng 4: phép thử tiên đoán M1 (tiêu chí dải, không hiệu chỉnh)", "from_ids_noholm", ["M1"]),
]
ROW = re.compile(r"^\| `([^`]+)` − `([^`]+)` \| ([^|]*?) \|[^|]*\| \*\*([^*]+)\*\* \|")


def readme_numbers(text: str) -> dict:
    """{(a, b, scope): 'diff [lo; hi]'} from the README comparison rows (scope without the ' — note' part)."""
    out = {}
    for line in text.splitlines():
        m = ROW.match(line)
        if m:
            out[(m.group(1), m.group(2), m.group(3).split(" — ")[0].strip())] = m.group(4).strip()
    return out


def holm(p: list) -> list:
    """Holm step-down adjusted p-values, in the input order."""
    order = sorted(range(len(p)), key=lambda i: p[i])
    adj, run = [0.0] * len(p), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = round(run, 6)
    return adj


def _rows_for(reg: dict, kind: str, spec) -> list:
    if kind == "pairs":
        return [(a, b, f) for a, b, f in spec]
    exps = {e["id"]: e for e in reg["experiments"]}
    return [
        (c["a"], c["b"], c.get("filter"))
        for i in spec
        for c in exps[i].get("comparisons", [])
        if kind == "from_ids_noholm" or any(s in c["a"] for s in ("aac", "duac"))
    ]


def build_tables(registry: dict, readme: dict) -> str:
    data, out = br.Data(registry), []
    for title, kind, spec in FAMILIES:
        rows = []
        for a, b, flt in _rows_for(registry, kind, spec):
            c = br.compare(data, a, b, flt)
            if c is not None:
                rows.append((a, b, br.scope_text(flt), c))
        adj = holm([r[3]["p"] for r in rows]) if kind != "from_ids_noholm" else [None] * len(rows)
        out += [
            f"### {title}",
            "",
            "| So sánh (A − B) | Phạm vi | Success A / B (%) | Hiệu, điểm % [CI 95%] | p McNemar | "
            "p Holm | n cặp | Khớp README |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for (a, b, scope, c), ph in zip(rows, adj):
            got = readme.get((a, b, scope))
            mark = "—" if got is None else ("✓" if got == br.fmt_pp(c) else "✗")
            out.append(
                f"| `{a}` − `{b}` | {scope} | {c['ra']:.1f} / {c['rb']:.1f} | **{br.fmt_pp(c)}** | {c['p']:.3f} | "
                f"{'—' if ph is None else f'{ph:.3f}'} | {c['n']} | {mark} |"
            )
        out.append("")
    return "\n".join(out)


def main() -> int:
    reg = json.loads((ROOT / "results" / "experiments.json").read_text())
    md = build_tables(reg, readme_numbers(STATUS.read_text() if STATUS.exists() else ""))
    head = (
        "# Bảng số cho paper\n\nSinh bởi `analysis/paper_tables.py` từ CSV theo từng episode; Holm trong từng họ "
        "(docs/PAPER_OUTLINE.md mục 3). Cột cuối đối chiếu với bảng tự động trong README.\n\n"
    )
    OUT.write_text(head + md + "\n")
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
