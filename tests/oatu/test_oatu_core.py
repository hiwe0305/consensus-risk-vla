"""OATU E0/E1 unit and property tests (CPU, no simulator, no server).

.venv-vlabench/bin/python tests/oatu/test_oatu_core.py        # built-in runner (pytest is not installed)
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "flowbased_aac"))

from flowbased_aac.ccs import VARIANTS, select_chunk  # noqa: E402
from flowbased_aac.oatu.flow_server import capture_step_for_tau  # noqa: E402
from flowbased_aac.oatu.headroom import cluster_bootstrap, heldout_headroom, naive_headroom, stable_argmax  # noqa: E402
from flowbased_aac.oatu.policy import candidate_roles, medoid_select, two_medoids, pairwise_distance  # noqa: E402
from flowbased_aac.oatu.seeding import continuation_seed, deterministic_seed  # noqa: E402
from flowbased_aac.oatu.records import BranchOutcome, RecordStore, assign_splits  # noqa: E402


# ----------------------------------------------------------------- flow time / normalization (doc 9.2, 3.3)
def test_capture_step_grid():
    assert capture_step_for_tau(0.5, 10) == 5
    assert capture_step_for_tau(0.3, 10) == 3
    for bad in (0.0, 1.0, 0.55):
        try:
            capture_step_for_tau(bad, 10)
        except ValueError:
            continue
        raise AssertionError(f"tau={bad} accepted")


def test_openpi_to_doc_convention_posterior_mean():
    """For an exact linear interpolant the posterior mean of a single data point is the data point itself.

    openpi: x_t = t eps + (1 - t) a, v_openpi = eps - a; doc: tau = 1 - t, v_doc = -v_openpi,
    mu = x + (1 - tau) v_doc must equal a, and x must equal (1 - tau) eps + tau a."""

    rng = np.random.default_rng(0)
    a, eps = rng.normal(size=(10, 32)), rng.normal(size=(10, 32))
    for t in (0.9, 0.5, 0.3):
        x = t * eps + (1 - t) * a
        tau, v_doc = 1 - t, -(eps - a)
        assert np.allclose(x, (1 - tau) * eps + tau * a)
        assert np.allclose(x + (1 - tau) * v_doc, a)


def test_euler_iterate_lands_on_grid():
    """After k Euler steps of dt = -1/10 from t = 1 the time carry is 1 - k/10 (float32 drift << 1e-4)."""

    t = np.float32(1.0)
    for k in range(10):
        assert abs(float(t) - (1 - k / 10)) < 1e-5
        t = np.float32(t + np.float32(-0.1))


# ----------------------------------------------------------------- seeding
def test_seeds_order_independent_and_candidate_free():
    a = continuation_seed(1, "d", 0, 3)
    _ = [deterministic_seed(i) for i in range(100)]  # unrelated calls in between
    assert continuation_seed(1, "d", 0, 3) == a
    assert continuation_seed(1, "d", 1, 3) != a and continuation_seed(1, "d2", 0, 3) != a
    assert 0 <= a < 2**31


# ----------------------------------------------------------------- records / splits (doc 5.3, 9.5)
def _outcome(j=0, r=0, valid=True, y=True):
    return BranchOutcome(
        decision_id="d",
        candidate_index=j,
        continuation_seed=r,
        protocol_id="p",
        snapshot_restore_hash="h",
        executed_h=8,
        evaluation_horizon_T=200,
        continuation_policy_id="c",
        terminal_success=y if valid else None,
        task_progress=1.0 if valid else None,
        intention_score=1.0 if valid else None,
        end_step=50,
        n_continuation_decisions=3,
        post_h_state=None,
        final_state_hash="f",
        branch_valid=valid,
        error_reason=None if valid else "boom",
    )


def test_record_store_unique_and_resume():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "o.jsonl"
        s = RecordStore(p, BranchOutcome)
        s.append(_outcome(0, 0))
        try:
            s.append(_outcome(0, 0))
            raise AssertionError("duplicate key accepted")
        except KeyError:
            pass
        s.append(_outcome(1, 0, valid=False))
        with open(p, "a") as h:
            h.write('{"decision_id": "d", "cand')  # torn last line of an interrupted run
        s2 = RecordStore(p, BranchOutcome)
        assert ("d", 0, 0, "p") in s2 and len(s2.read()) == 2
        try:
            RecordStore(Path(d) / "x.jsonl", BranchOutcome).append(
                BranchOutcome(**{**json.loads(p.read_text().splitlines()[1]), "error_reason": None})
            )
            raise AssertionError("invalid branch without reason accepted")
        except ValueError:
            pass


def test_splits_by_episode_disjoint_deterministic():
    eps = [f"T1/task/ep{i:02d}" for i in range(50)]
    s1, s2 = assign_splits(eps + eps[:10], seed=3), assign_splits(list(reversed(eps)), seed=3)
    assert s1 == s2
    tr = {e for e, v in s1.items() if v == "train"}
    va = {e for e, v in s1.items() if v == "val"}
    te = {e for e, v in s1.items() if v == "test"}
    assert tr.isdisjoint(va) and tr.isdisjoint(te) and va.isdisjoint(te) and len(tr | va | te) == 50
    assert (len(tr), len(va), len(te)) == (30, 10, 10)


# ----------------------------------------------------------------- medoid parity / roles (doc Algorithm 1, 9.6)
def _two_cluster_samples(seed=0):
    rng = np.random.default_rng(seed)
    base = np.zeros((10, 7))
    base[:, 0] = np.linspace(0, 0.09, 10)
    base[:, 3] = np.pi
    base[:, 6] = 1.0
    s = np.repeat(base[None], 12, 0) + rng.normal(0, 0.002, (12, 10, 7)) * np.r_[np.ones(3), np.zeros(4)]
    s[8:, :, 1] += 0.08  # second mode: 4 samples shifted 8 cm
    s[..., 6] = 1.0
    return s


def test_medoid_wrapper_equals_ccs():
    s = _two_cluster_samples()
    j, D = medoid_select(s, 8)
    assert j == select_chunk(s, 8, None, 0, VARIANTS["medoid"]).index
    assert j < 8 and D.shape == (12,)


def test_roles_and_two_medoids():
    s = _two_cluster_samples()
    j, _ = medoid_select(s, 8)
    labels = two_medoids(pairwise_distance(s, 8), j)
    assert len(set(labels[:8])) == 1 and len(set(labels[8:])) == 1 and labels[0] != labels[8]
    roles = candidate_roles(s, 8, j, n_random=1, seed=5)
    flat = {r for v in roles.values() for r in v}
    assert {"medoid", "sample0", "second_mode", "outlier", "random"} <= flat
    sm = [k for k, v in roles.items() if "second_mode" in v][0]
    assert sm >= 8 and 4 <= len(roles) <= 6
    assert roles == candidate_roles(s, 8, j, n_random=1, seed=5)  # deterministic


# ----------------------------------------------------------------- headroom statistics (doc Algorithm 5, 8.3)
def test_winners_curse_naive_vs_heldout():
    """All candidates have the same true success p = 0.5: naive in-sample headroom is biased up, held-out is ~0."""

    rng = np.random.default_rng(1)
    naive, held = [], []
    keep = list(range(6))
    for _ in range(3000):
        M = (rng.random((6, 3)) < 0.5).astype(float)
        naive.append(naive_headroom(keep, M, 2))
        held.append(heldout_headroom(keep, M, 2)[0])
    assert np.mean(naive) > 0.3
    assert abs(np.mean(held)) < 0.03


def test_heldout_detects_real_headroom():
    rng = np.random.default_rng(2)
    keep, held = list(range(5)), []
    for _ in range(2000):
        p = np.array([0.2, 0.2, 0.9, 0.2, 0.2])  # candidate 2 is truly better; medoid = 0
        M = (rng.random((5, 4)) < p[:, None]).astype(float)
        held.append(heldout_headroom(keep, M, 0)[0])
    assert np.mean(held) > 0.4


def test_tie_rules():
    assert stable_argmax([0.5, 0.5, 0.2], [3, 7, 9], "lowest_index", 7) == 3
    assert stable_argmax([0.5, 0.5, 0.2], [3, 7, 9], "medoid", 7) == 7
    keep, M = [0, 4], np.ones((2, 3))
    assert heldout_headroom(keep, M, 4, "lowest_index")[0] == 0.0


def test_cluster_bootstrap_uses_clusters():
    v = [1.0] * 10 + [0.0] * 10
    one_cluster_each = cluster_bootstrap(v, [f"e{i}" for i in range(20)], 500, 0)
    two_clusters = cluster_bootstrap(v, ["a"] * 10 + ["b"] * 10, 500, 0)
    assert two_clusters["hi"] - two_clusters["lo"] > one_cluster_each["hi"] - one_cluster_each["lo"]
    assert two_clusters["clusters"] == 2


# ----------------------------------------------------------------- trace comparison (render-noise-aware gate)
def test_compare_traces_verdicts():
    from flowbased_aac.oatu.branch import compare_traces

    base = [["D", "p0", "i0", "go", None], ["C", "p1", "i1", "go", "r1"], ["C", "p2", "i2", "go", "r2"]]
    same = [list(x) for x in base]
    assert compare_traces(base, same, "f", "f")["verdict"] == "identical"
    noisy = [list(x) for x in base]
    noisy[1][2] = "i1x"
    noisy[2] = ["C", "p2x", "i2x", "go", "r2x"]
    assert compare_traces(base, noisy)["verdict"] == "render_noise"  # image first, physics only afterwards
    phys = [list(x) for x in base]
    phys[1][1] = "p1x"
    assert compare_traces(base, phys)["verdict"] == "unexplained_physics"
    prm = [list(x) for x in base]
    prm[2][3] = "other"
    assert compare_traces(base, prm)["verdict"] == "unexplained_prompt"
    srv = [list(x) for x in base]
    srv[1][4] = "r1x"
    assert compare_traces(base, srv)["verdict"] == "unexplained_server"
    assert compare_traces(base, same[:2])["verdict"] == "unexplained_end"
    assert compare_traces(base, same, "f", "g")["verdict"] == "unexplained_end"


def test_stratified_selection_counts():
    from flowbased_aac.oatu.branch import select_decisions
    from flowbased_aac.oatu.records import DecisionRecord

    def dec(task, ep, k):
        e = f"T1/{task}/ep{ep:02d}"
        return DecisionRecord(
            decision_id=f"{e}/d{k:03d}",
            source_episode_id=e,
            task_id=task,
            track_or_suite="T1",
            initial_seed=ep,
            decision_step=8 * k,
            decision_index=k,
            source_policy="m",
            checkpoint_id="c",
            env_version="v",
            controller_type="c",
            observation_ref=None,
            simulator_snapshot_ref="s",
            snapshot_hash="h",
            model_signature="m",
            action_space="absolute",
            H=10,
            h=8,
            N=20,
            tau=0.5,
            action_normalization_id="n",
            flow_time_convention="noise_to_data",
            outcome_protocol_id="p",
            policy_seed=1,
            max_episode_steps=200,
            medoid_index=0,
            strata={"phase": "approach"},
        )

    decs = [dec(t, e, k) for t in ("a", "b", "c") for e in range(4) for k in range(5)]
    outcome = {"a": [1, 1, 1, 1], "b": [0, 0, 0, 0], "c": [1, 0, 1, 0]}  # all success / all failure / mixed
    eps = {
        f"T1/{t}/ep{e:02d}": {"task": t, "success": bool(v[e]), "error": ""}
        for t, v in outcome.items()
        for e in range(4)
    }
    sel = select_decisions(decs, "stratified:2:2", 0, eps)
    per_task = {t: sorted({d.source_episode_id for d in sel if d.task_id == t}) for t in outcome}
    assert all(len(v) == 2 for v in per_task.values()), per_task
    assert len(sel) == 3 * 2 * 2
    c = per_task["c"]
    assert sorted(eps[e]["success"] for e in c) == [False, True]  # mixed task: one of each


def run_all() -> int:
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except Exception as exc:  # noqa: BLE001
                fails += 1
                print(f"FAIL {name}: {type(exc).__name__}: {exc}")
    print("ALL PASS" if not fails else f"{fails} FAILED")
    return int(fails > 0)


if __name__ == "__main__":
    sys.exit(run_all())
