import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import failure_taxonomy as ft  # noqa: E402


def test_category_of_episode():
    assert ft.category(success=1, intention=1.0, progress=1.0) == "success"
    assert ft.category(success=0, intention=0.0, progress=0.0) == "wrong_or_no_target"
    assert ft.category(success=0, intention=1.0, progress=0.0) == "target_reached_no_subgoal"
    assert ft.category(success=0, intention=1.0, progress=0.5) == "partial_then_timeout"
    assert ft.category(success=0, intention=0.0, progress=0.5) == "partial_without_target"
