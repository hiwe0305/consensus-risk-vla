"""Q1 branched rollouts: state sampling and estimators (analysis/q_branch.py)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import q_branch as q  # noqa: E402


def _eps():
    # two cells; episode lengths n (decisions); short episodes cannot host late decisions
    return [{"track": "T1", "task": "a", "ep": e, "n": n} for e, n in enumerate([3, 5, 13, 25, 25, 9, 2, 30])] + [
        {"track": "T2", "task": "b", "ep": e, "n": 25} for e in range(6)
    ]


def test_pick_states_only_running_episodes_and_deterministic():
    s1 = q.pick_states(_eps(), per_cell=4, j_max=12, seed=7)
    s2 = q.pick_states(_eps(), per_cell=4, j_max=12, seed=7)
    assert s1 == s2
    n_of = {(e["track"], e["task"], e["ep"]): e["n"] for e in _eps()}
    for s in s1:
        assert 1 <= s["j"] <= 12
        assert n_of[(s["track"], s["task"], s["ep"])] > s["j"]  # the episode is still running at decision j
    keys = [(s["track"], s["task"], s["ep"]) for s in s1]
    assert len(keys) == len(set(keys))  # one decision per episode
    assert sum(1 for s in s1 if s["track"] == "T2") == 4


def test_crossfit_oracle_is_honest_under_pure_noise():
    # cand 0 succeeds only in rollout 1, cand 1 only in rollout 2: picking on one fold and scoring on the other gives 0
    y = np.array([[[1, 0], [0, 1]]])
    assert q.crossfit_oracle(y).tolist() == [0.0]


def test_crossfit_oracle_finds_a_real_winner_and_handles_ties():
    y = np.zeros((2, 4, 2))
    y[0, 2] = 1  # state 0: candidate 2 always succeeds
    y[1] = 1  # state 1: everything succeeds (ties)
    assert q.crossfit_oracle(y).tolist() == [1.0, 1.0]


def test_crossfit_oracle_scores_the_expectation_over_ties():
    # fold 0 ties candidates 0, 1, 2, which score 1, 0, 0 on fold 1; fold 1 picks candidate 0, which scores 1 on fold 0
    y = np.array([[[1, 1], [1, 0], [1, 0], [0, 0]]], dtype=float)
    assert np.allclose(q.crossfit_oracle(y), [(1 / 3 + 1) / 2])
    draws = [q.crossfit_oracle(y, np.random.default_rng(i))[0] for i in range(3000)]  # registered rule: random ties
    assert set(draws) == {0.5, 1.0} and abs(np.mean(draws) - 2 / 3) < 0.02


def test_values_medoid_and_random_candidate():
    y = np.array([[[1, 1], [0, 0], [1, 0], [0, 0]]], dtype=float)
    v = q.values(y, np.array([2]))
    assert v["med"].tolist() == [0.5]
    assert v["rand"].tolist() == [0.375]


def test_icc_between_candidate_share():
    y_between = np.array([[[1, 1], [0, 0]]], dtype=float)  # outcome set by the candidate, no rollout noise
    assert q.icc(y_between) == 1.0
    y_noise = np.array([[[1, 0], [1, 0]]], dtype=float)  # same candidate value, all variation is rollout noise
    assert q.icc(y_noise) == -1.0  # unbiased components: B = 0 - 0.5/2, W = 0.5


def test_spearman_within_skips_constant_states():
    scores = np.array([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]])
    qbar = np.array([[1.0, 0.5, 0.0], [1.0, 1.0, 1.0]])  # state 1: no candidate differs -> excluded
    rho, n = q.spearman_within(scores, qbar)
    assert n == 1 and np.isclose(rho, -1.0)


def test_grade_headroom_rules():
    assert q.grade_headroom(0.05, (0.02, 0.08)) == "HEADROOM"
    assert q.grade_headroom(0.01, (-0.01, 0.029)) == "NO_HEADROOM"
    assert q.grade_headroom(0.03, (-0.01, 0.06)) == "INCONCLUSIVE"
    assert q.grade_headroom(0.02, (0.005, 0.04)) == "INCONCLUSIVE"  # above zero but below the 3-point floor


def test_grade_validity():
    assert q.grade_validity(0.0004, 0.01, (-0.03, 0.05))
    assert not q.grade_validity(0.004, 0.01, (-0.03, 0.05))  # restoration off by 4 mm
    assert not q.grade_validity(0.0004, 0.07, (0.01, 0.12))  # medoid branch does not reproduce the episodes


def test_pad_states_of_different_length():
    padded, length = q.pad_rows([np.arange(3.0), np.arange(5.0)])
    assert padded.shape == (2, 5) and length.tolist() == [3, 5]
    assert np.isnan(padded[0, 3:]).all() and padded[1].tolist() == [0, 1, 2, 3, 4]


def test_fe_slope_recovers_within_state_slope():
    rng = np.random.default_rng(1)
    x = rng.normal(1, 0.4, (300, 20))
    y = rng.normal(0, 5, (300, 1)) - 2.0 * x  # large state effects, slope -2 inside states
    b = q.fe_slope(y, x)
    assert abs(b - (-2.0)) < 1e-9


def test_fe_quadratic_finds_curvature():
    x = np.tile(np.linspace(0.5, 1.5, 20), (50, 1))
    y = 3.0 + 0.0 * x + 4.0 * (x - 1) ** 2
    lin, quad = q.fe_quadratic(y, x)
    assert abs(quad - 4.0) < 1e-9 and abs(lin) < 1e-9


def test_survival_weights():
    n = np.array([3, 5, 13, 25])
    w = q.survival(n, 4)
    assert w.tolist() == [1.0, 1.0, 0.75, 0.75]  # P(n > j) for j = 1..4


def test_relative_risk_halves():
    rng = np.random.default_rng(0)
    s = rng.normal(0, 0.01, (2, 20, 10, 7))
    s[..., 3:6] = 0.0
    r, a, b = q.rel_and_halves(s, np.random.default_rng(0))
    assert r.shape == a.shape == b.shape == (2, 20)
    assert np.allclose(r.mean(axis=1), 1.0) and np.allclose(a.mean(axis=1), 1.0)


def test_slope_inflation_is_one_without_measurement_error_and_detects_compression():
    true = np.random.default_rng(0).normal(1, 0.4, (200, 20))
    assert np.isclose(q.slope_inflation(true, true), 1.0)
    obs = 1 + 0.8 * (true - 1)  # in-sample contrasts compressed by 0.8
    assert np.isclose(q.slope_inflation(true, obs), 1 / 0.8)


def test_micro_slope_divides_by_the_inflation_and_recovers_the_held_out_slope():
    rng = np.random.default_rng(2)
    true = rng.normal(1, 0.4, (400, 20))
    obs = 1 + 0.8 * (true - 1)
    y = rng.normal(0, 1, (400, 1)) - 0.02 * true
    assert np.isclose(q.micro_slope(y, obs, q.slope_inflation(true, obs)), -2.0 * q.T_C0)


def test_held_and_observed_risk_use_disjoint_references():
    rng = np.random.default_rng(3)
    s = rng.normal(0, 0.01, (40, 10, 7))
    s[:, :, 3:6] = 0.0
    held, obs = q.held_and_observed(s[:20], s[20:])
    assert held.shape == obs.shape == (20,) and np.isclose(obs.mean(), 1.0)
    moved = s.copy()
    moved[30:] += 0.05  # the held-out reference moves, the pool does not
    held2, obs2 = q.held_and_observed(moved[:20], moved[20:])
    assert np.allclose(obs, obs2) and not np.allclose(held, held2)


def _write_state(d, i, success, error):
    k, m = success.shape
    np.savez(
        d / f"s{i:04d}.npz",
        success=success.astype(np.int8),
        error=error,
        progress=np.zeros((k, m), np.float32),
        intention=np.zeros((k, m), np.float32),
        pos_dev=np.zeros((k, m), np.float32),
        next_dev=np.float32(0),
    )


def test_load_results_drops_error_states_or_counts_the_error_as_failure(tmp_path):
    np.savez(tmp_path / "in.npz", ep=np.arange(3))
    ok, err = np.ones((4, 2)), np.zeros((4, 2), bool)
    bad = err.copy()
    bad[1, 0] = True
    _write_state(tmp_path, 0, ok, err)
    _write_state(tmp_path, 1, ok, bad)  # state 2 has no file: never counted in either mode
    z, keep, y, *_, errs = q.load_results(tmp_path / "in.npz", tmp_path)
    assert keep.tolist() == [0] and errs == 1
    z, keep, y, *_, errs = q.load_results(tmp_path / "in.npz", tmp_path, errors="fail")
    assert keep.tolist() == [0, 1] and errs == 1
    assert y[1, 1, 0] == 0 and y[1].sum() == 7  # only the failed rollout becomes a failure


def test_missing_states_lists_states_without_a_result_file(tmp_path):
    ok, err = np.ones((4, 2)), np.zeros((4, 2), bool)
    _write_state(tmp_path, 0, ok, err)
    _write_state(tmp_path, 2, ok, err)
    assert q.missing_states(4, tmp_path) == [1, 3]


def test_sensitivity_flags_a_changed_verdict():
    main = {"headroom": "HEADROOM", "consensus": "NO_RELATION", "Q1b_B1": "CONSISTENT"}
    assert q.same_verdicts(main, dict(main)) == {"robust": True, "changed": []}
    assert q.same_verdicts(main, {**main, "headroom": "INCONCLUSIVE"}) == {"robust": False, "changed": ["headroom"]}


def test_dispersion_half_splits_inside_each_cell():
    # cell b is far more dispersed than cell a: a global median would put whole cells on one side
    d = np.array([1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0])
    cell = np.array(list("aaaabbbb"))
    assert q.dispersion_half(d, cell).tolist() == [False, False, True, True, False, False, True, True]


def test_regimes_count_luck_as_luck():
    # every candidate has the same Q = 0.3: the medoid "misses" in about half the states, and so does a random candidate
    rng = np.random.default_rng(0)
    y = (rng.random((4000, 20, 2)) < 0.3).astype(float)
    r = q.regimes(y, np.zeros(4000, int), np.tile(np.arange(1, 13), 334)[:4000])
    assert abs(r["medoid_missed"]["est"] - 0.49) < 0.03
    lo, hi = r["medoid_missed_minus_random"]["ci"]
    assert lo < 0 < hi


def test_regimes_all_fail_and_position():
    y = np.zeros((4, 20, 2))
    y[2] = 1
    y[3, 5, 0] = 1
    r = q.regimes(y, np.zeros(4, int), np.array([1, 12, 3, 9]))
    assert r["all_fail"]["est"] == 0.5 and r["all_succeed"]["est"] == 0.25 and r["mixed"]["est"] == 0.25
    assert r["all_fail_early"]["est"] == 0.5 and r["all_fail_late"]["est"] == 0.5


def test_headroom_contrast_verdict():
    h = np.r_[np.full(50, 0.2), np.zeros(50)] + np.random.default_rng(0).normal(0, 0.01, 100)
    hi = np.r_[np.ones(50, bool), np.zeros(50, bool)]
    assert q.headroom_by_half(h, hi)["verdict"] == "MORE_WHEN_DISPERSED"
    assert q.headroom_by_half(h, ~hi)["verdict"] == "LESS_WHEN_DISPERSED"
    assert q.headroom_by_half(np.random.default_rng(1).normal(0, 1, 100), hi)["verdict"] == "NOT_SHOWN"


def test_dispersion_effect_adjusted_for_decision_index():
    # H grows with j only; dispersed states are later: raw contrast positive, adjusted contrast zero
    rng = np.random.default_rng(0)
    j = rng.integers(1, 13, 600)
    high = rng.random(600) < j / 13
    cell = np.repeat(np.arange(50), 12)
    h = 0.02 * j + rng.normal(0, 0.01, 600)
    r = q.headroom_by_half(h, high, j=j, cell=cell)
    assert r["difference"]["ci"][0] > 0
    assert abs(r["difference_adjusted"]["est"]) < 0.004
