import ast
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))

import registry_en  # noqa: E402


def test_every_entry_of_the_paper_is_translated():
    reg = json.loads((ROOT / "results" / "experiments.json").read_text())
    en = json.loads((ROOT / "results" / "registry_en.json").read_text())["entries"]
    missing, extra = registry_en.coverage(reg, en)
    assert missing == [] and extra == []


def test_render_takes_metadata_from_the_original():
    reg = {
        "experiments": [
            {"id": "K9", "status": "done", "arms": ["vclu:x_h8"], "title": "gốc"},
            {"id": "J1", "status": "draft", "title": "other project"},
        ]
    }
    en = {"K9": {"title": "English", "result": "BELOW."}}
    audit = {
        "K9": {
            "registry_commit": "abc1234",
            "registered": "2026-12-15 10:30",
            "verdict": "versioning verified",
            "runs": 50,
        }
    }
    md = registry_en.render(reg, en, audit)
    assert "## K9: English" in md and "`abc1234`" in md and "`vclu:x_h8`" in md and "**Result.** BELOW." in md
    assert "J1" not in md


def test_registry_ids_are_unique():
    ids = [e["id"] for e in json.loads((ROOT / "results" / "experiments.json").read_text())["experiments"]]
    assert len(ids) == len(set(ids))


def test_analysis_scripts_carry_the_code_of_their_registry_entry():
    """A script whose docstring opens with a post hoc code (S1, S2, ...) is the script of that entry and no other."""
    entries = json.loads((ROOT / "results" / "experiments.json").read_text())["experiments"]
    script = {e["id"]: e.get("script") for e in entries}
    wrong = []
    for p in sorted((ROOT / "analysis").glob("*.py")):
        m = re.match(r"(S\d+)\b", ast.get_docstring(ast.parse(p.read_text())) or "")
        # an entry without a script field (S8) names no script to compare with, but it must exist
        if m and (m[1] not in script or script[m[1]] not in (None, f"analysis/{p.name}")):
            wrong.append((p.name, m[1]))
    assert wrong == []
