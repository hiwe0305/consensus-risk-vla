"""tools/cluster/tracker.arm_count: RoboCasa arms (rcclu) are counted per task, and a job_arms entry 'arm@TaskA,TaskB'
restricts the count to the tasks that one job runs (H1 splits ampmedoid_h50 over three jobs)."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "cluster"))
# Cluster scripts (tools/cluster/) are kept out of the public repository: skip when absent.
tracker = pytest.importorskip("tracker")

PROG = {
    "robocasa": {
        "ampmedoid_h50/KettleBoiling": 30,
        "ampmedoid_h50/LoadDishwasher": 100,
        "ampmedoid_h50/PreSoakPan": 7,
        "fixed_25/KettleBoiling": 60,
    }
}


def test_job_subset_of_tasks():
    assert tracker.arm_count(PROG, "rcclu:ampmedoid_h50@KettleBoiling,LoadDishwasher", None, {"all": 500}) == (130, 200)


def test_whole_arm_over_five_tasks():
    assert tracker.arm_count(PROG, "rcclu:ampmedoid_h50", None, {"all": 500}) == (137, 500)


def test_named_spec_caps_each_task():
    assert tracker.arm_count(PROG, "rcclu:fixed_25", None, "robocasa_5x50") == (50, 250)


def test_job_arms_reads_per_job_entry():
    reg = {
        "experiments": [
            {
                "id": "H1",
                "title": "t",
                "jobs": ["aacduac-h1-amp-a"],
                "job_arms": {"aacduac-h1-amp-a": ["rcclu:ampmedoid_h50@KettleBoiling,LoadDishwasher"]},
                "expected_arms": {"rcclu:ampmedoid_h50": {"all": 500}},
            }
        ]
    }
    exp_id, _, arms, _, specs = tracker.job_arms(reg, "aacduac-h1-amp-a")
    assert (exp_id, arms) == ("H1", ["rcclu:ampmedoid_h50@KettleBoiling,LoadDishwasher"])
    assert tracker.arm_count(PROG, arms[0], None, tracker.spec_for(specs, arms[0])) == (130, 200)
