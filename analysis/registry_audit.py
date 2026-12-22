#!/usr/bin/env python3
"""Audit of the registry: was each experiment registered before its runs started?

For every experiment of results/experiments.json we take the arms it introduces (an arm belongs to the first experiment,
in order of registration, that lists it) and every run directory of those arms that holds a run_info.json. A run
records the commit of the code it ran (run_info.software.provenance.commit). The experiment counts as registered
before a run if its registry entry is present in results/experiments.json at that commit: the run's own code then
contained the registration, so the registration existed when the run started. Runs without provenance (the first
workstation runs, before the registry existed) are reported as such, with the date of the first commit of their
results and of the registry entry.

The audit needs the original git history. The public repository starts from a single commit, so there the script stops
without touching the included results; the history is available from the authors on request.

  python analysis/registry_audit.py  ->  results/registry_audit.json, results/registry_audit.md
"""

from __future__ import annotations

import glob
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
REG = "results/experiments.json"
REGISTRY_COMMIT = "1e037b45b66c1e43777779d71b5d6d7480b96598"  # created results/experiments.json, 2026-12-03
OUT_JSON = ROOT / "results" / "registry_audit.json"
OUT_MD = ROOT / "results" / "registry_audit.md"


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def has_original_history() -> bool:
    return git("cat-file", "-t", REGISTRY_COMMIT) == "commit"


def entry_commit(eid: str) -> tuple[str, str]:
    """First commit whose registry contains the entry, and its date."""
    out = git("log", "--reverse", "--format=%H %ad", "--date=format:%Y-%m-%d %H:%M", "-S", f'"id": "{eid}"', "--", REG)
    line = out.split("\n")[0] if out else ""
    return (line.split(" ", 1)[0], line.split(" ", 1)[1]) if line else ("", "")


_REG_AT: dict[str, str] = {}


def registry_at(commit: str) -> str:
    if commit not in _REG_AT:
        _REG_AT[commit] = git("show", f"{commit}:{REG}")
    return _REG_AT[commit]


def first_result_commit(paths: list[str]) -> str:
    dates = [
        git("log", "--reverse", "--format=%ad", "--date=format:%Y-%m-%d %H:%M", "--", p).split("\n")[0] for p in paths
    ]
    dates = [d for d in dates if d]
    return min(dates) if dates else ""


def main() -> int:
    if not has_original_history():
        print(
            "registry_audit: original git history not found; results/registry_audit.* left unchanged", file=sys.stderr
        )
        return 1
    reg = json.loads((ROOT / REG).read_text())
    exps = reg["experiments"]
    order = sorted(exps, key=lambda e: entry_commit(e["id"])[1] or "9999")
    owner: dict[str, str] = {}
    for e in order:
        for a in e.get("arms", []):
            owner.setdefault(a, e["id"])

    rows = []
    for e in exps:
        eid = e["id"]
        c, date = entry_commit(eid)
        new_arms = [a for a in e.get("arms", []) if owner.get(a) == eid]
        n_runs = n_prov = n_before = 0
        dirs, pushed = [], []
        for a in new_arms:
            if ":" not in a:  # arm not tied to a registered run (e.g. J1b branches a/b): no episodes to audit
                continue
            run, arm = a.split(":", 1)
            root = reg["runs"].get(run, {}).get("root")
            if not root:
                continue
            for ep in glob.glob(str(ROOT / root / "**" / arm / "**" / "episodes.csv"), recursive=True):
                n_runs += 1
                d = Path(ep).parent
                dirs.append(str(d.relative_to(ROOT)))
                info = d / "run_info.json"
                prov = json.loads(info.read_text()).get("software", {}).get("provenance", {}) if info.exists() else {}
                rc = prov.get("commit")
                if not rc or not git("cat-file", "-t", rc):
                    continue
                n_prov += 1
                pushed.append(prov.get("pushed_at", ""))
                if f'"id": "{eid}"' in registry_at(rc):
                    n_before += 1
        first = first_result_commit(sorted(set(dirs))) if dirs else ""
        if not new_arms:
            kind = "post hoc analysis" if e.get("post_hoc") else "offline probe or analysis"
        elif not n_runs:
            kind = "no per-episode results in the repository"
        elif n_before == n_runs:
            kind = "versioning verified: every run's code contained the entry (not proof that outcomes were unseen)"
        elif n_prov and n_before == 0:
            # the cluster code was pushed before the entry and not re-pushed; provenance cannot decide
            kind = f"undecided: code pushed {min(pushed)}, before the entry; results committed {first}"
        elif n_prov:
            kind = f"partly versioning verified ({n_before}/{n_runs} runs)"
        elif first and date and first < date:
            kind = "exploratory: results committed before the entry existed"
        else:
            kind = "supported: entry committed before the first results (no run provenance)"
        rows.append(
            {
                "id": eid,
                "title": e.get("title", ""),
                "post_hoc": bool(e.get("post_hoc")),
                "registry_commit": c[:7],
                "registered": date,
                "registered_at_field": e.get("registered_at", ""),
                "new_arms": new_arms,
                "runs": n_runs,
                "runs_with_provenance": n_prov,
                "runs_after_registration": n_before,
                "first_result_commit": first,
                "verdict": kind,
            }
        )

    OUT_JSON.write_text(json.dumps(rows, indent=1, ensure_ascii=False) + "\n")
    lines = [
        "| Id | Registered (commit) | Runs | Runs whose code contained the entry | First results committed | Verdict |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['id']} | {r['registered']} ({r['registry_commit']}) | {r['runs']} | "
            f"{r['runs_after_registration']} | {r['first_result_commit']} | {r['verdict']} |"
        )
    OUT_MD.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
