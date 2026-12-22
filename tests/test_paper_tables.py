"""A5 (docs/PLAN_2026-12-06.md): every paired difference in the paper tables matches the auto-generated README table."""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import paper_tables  # noqa: E402
import pytest  # noqa: E402

# The cross-check reads the AUTO tables of docs/PROJECT_STATUS.md; the release package ships without docs/.
STATUS = ROOT / "docs" / "PROJECT_STATUS.md"
NO_AUTO_README = not STATUS.exists() or "<!-- AUTO:" not in STATUS.read_text()


def _build():
    reg = json.loads((ROOT / "results" / "experiments.json").read_text())
    readme = paper_tables.readme_numbers(STATUS.read_text())
    return paper_tables.build_tables(reg, readme)


@pytest.mark.skipif(NO_AUTO_README, reason="no status page with AUTO tables (release package)")
def test_numbers_match_readme():
    md = _build()
    assert "✗" not in md, [l for l in md.splitlines() if "✗" in l]
    assert md.count("✓") >= 5


def test_holm_is_monotone_and_not_below_raw():
    adj = paper_tables.holm([0.01, 0.04, 0.03, 0.5])
    assert adj == [0.04, 0.09, 0.09, 0.5]


def test_readme_numbers_parses_a_row():
    row = (
        "| `vclu:medoid_h8` − `vclu:sample0_h8` | tất cả | 36.6 / 24.3 | **+12.3 [+10.3; +14.4]** | 0.000 | 2460 | "
        "≥ +6 | ĐẠT |"
    )
    assert paper_tables.readme_numbers(row) == {("vclu:medoid_h8", "vclu:sample0_h8", "tất cả"): "+12.3 [+10.3; +14.4]"}


def test_main_runs_without_the_status_page(tmp_path, monkeypatch):
    monkeypatch.setattr(paper_tables, "STATUS", tmp_path / "missing.md")
    monkeypatch.setattr(paper_tables, "OUT", tmp_path / "paper_tables.md")
    assert paper_tables.main() == 0
    md = (tmp_path / "paper_tables.md").read_text()
    assert "+12.3 [+10.3; +14.4]" in md and "✗" not in md


def _cells(md: str) -> list:
    """Table rows without the last column (the status-page check, "—" in the public repository)."""
    return [ln.rsplit("|", 2)[0] for ln in md.splitlines() if ln.startswith("| `")]


def test_included_tables_match_the_episode_logs():
    reg = json.loads((ROOT / "results" / "experiments.json").read_text())
    included = (ROOT / "results" / "paper_tables.md").read_text()
    assert _cells(paper_tables.build_tables(reg, {})) == _cells(included)
