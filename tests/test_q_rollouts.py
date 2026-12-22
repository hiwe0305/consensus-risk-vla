"""Q1 runner (tools/cluster/q_rollouts.py): one branch = the candidate's chunk, then the medoid_h8 policy to the end."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "tools" / "cluster" / "q_rollouts.py").exists():
    pytest.skip("tools/cluster is kept out of the public repository", allow_module_level=True)
sys.path.insert(0, str(ROOT / "tools" / "cluster"))
sys.path.insert(0, str(ROOT / "flowbased_aac"))
import q_rollouts as qr  # noqa: E402
from flowbased_aac.vlabench.eval_vlabench import SyntheticClient, SyntheticEnv  # noqa: E402


def _chunk(x0):
    c = np.zeros((10, 7))
    c[:, 0] = x0 + 0.01 * np.arange(10)
    c[:, 3] = 3.1
    c[:, 5] = -1.6
    c[:, 6] = 1.0
    return c


def test_branch_executes_the_candidate_first():
    env = SyntheticEnv("t", {})
    out = qr.rollout(env, SyntheticClient("aac"), _chunk(0.5), decision_step=0, max_steps=8)
    assert out["end_step"] == 8 and not out["success"]
    assert np.allclose(env.state, _chunk(0.5)[7])  # 8 steps of the candidate, nothing else


def test_branch_continues_with_the_policy_until_success():
    out = qr.rollout(SyntheticEnv("t", {}), SyntheticClient("aac"), _chunk(0.0), decision_step=0, max_steps=200)
    assert out["success"] and out["end_step"] == 45  # SyntheticEnv succeeds at its 45th step


def test_branch_respects_the_remaining_budget():
    out = qr.rollout(SyntheticEnv("t", {}), SyntheticClient("aac"), _chunk(0.0), decision_step=190, max_steps=200)
    assert not out["success"] and out["end_step"] == 200


def test_shard_skips_done_states(tmp_path):
    (tmp_path / "s0002.npz").write_bytes(b"x")
    assert qr.todo(n=6, shard=0, nshards=2, out=tmp_path) == [0, 4]
    assert qr.todo(n=6, shard=1, nshards=2, out=tmp_path) == [1, 3, 5]
