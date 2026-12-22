"""tools/cluster/tracker.arm_count: the pi0 LIBERO run (libpi0, outputs/libero/cluster_pi0) is counted from its own
progress key, not from the pi0.5 run (libclu)."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "cluster"))
# Cluster scripts (tools/cluster/) are kept out of the public repository: skip when absent.
tracker = pytest.importorskip("tracker")

PROG = {"libero": {"libero_10/medoid_h8": 500}, "libero_pi0": {"libero_10/medoid_h8": 120}}


def test_libpi0_reads_its_own_progress():
    assert tracker.arm_count(PROG, "libpi0:medoid_h8", None, None) == (120, 500)


def test_libclu_unchanged():
    assert tracker.arm_count(PROG, "libclu:medoid_h8", None, None) == (500, 500)
