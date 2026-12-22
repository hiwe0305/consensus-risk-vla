import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import registry_audit as ra  # noqa: E402
import pytest  # noqa: E402

# The audit reads the original git history, which the public repository and the anonymised package do not include.
needs_history = pytest.mark.skipif(not ra.has_original_history(), reason="original git history not available")


def test_refuses_to_run_without_the_original_history(tmp_path, monkeypatch):
    monkeypatch.setattr(ra, "REGISTRY_COMMIT", "0" * 40)
    monkeypatch.setattr(ra, "OUT_JSON", tmp_path / "audit.json")
    monkeypatch.setattr(ra, "OUT_MD", tmp_path / "audit.md")
    assert ra.main() == 1
    assert list(tmp_path.iterdir()) == []  # the included audit is not overwritten


@needs_history
def test_entry_commit_finds_the_first_registration():
    commit, date = ra.entry_commit("M1")
    assert commit and date.startswith("2026-12-06")
    assert '"id": "M1"' in ra.registry_at(commit)
    parent = ra.git("rev-parse", f"{commit}^")
    assert '"id": "M1"' not in ra.registry_at(parent)


@needs_history
def test_exploratory_runs_predate_the_registry():
    _, registered = ra.entry_commit("V1")
    first = ra.first_result_commit(["results/vlabench/full/T1/aac"])
    assert first and first < registered
