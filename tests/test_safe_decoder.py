"""S8 offline screen of the safe decoders (analysis/safe_decoder.py)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import safe_decoder as sd  # noqa: E402


def _cone(lengths, angles, h=8):
    """Straight paths from the origin, step positions t/h * L * (cos a, sin a, 0); fixed orientation, gripper open."""
    out = []
    for L, a in zip(lengths, angles):
        t = np.arange(1, h + 1)[:, None] / h
        p = t * L * np.array([np.cos(a), np.sin(a), 0.0])
        out.append(np.concatenate([p, np.zeros((h, 3)), np.ones((h, 1))], axis=1))
    return np.array(out)


def _geom():
    # directions spread +-0.9 rad, each with a short, a middle and a long sample: the medoid picks a short one. (With two
    # lengths symmetric about the mean every decoder faces an exact tie; with a spread of +-0.6 the length median wins.)
    ang = np.repeat([-0.9, -0.45, 0.0, 0.45, 0.9], 3)
    L = [0.7, 1.0, 1.3] * 5
    return _cone(L, ang), np.array(L)


def test_medoid_prefers_short_samples_in_a_cone():
    P, L = _geom()
    m = sd.pick(P, "medoid", origin=np.zeros(3), space="absolute")
    assert L[m] < L.mean()


def test_rescaled_center_and_shape_amplitude_do_not_shrink():
    P, L = _geom()
    for name in ("RCM", "SAM"):
        j = sd.pick(P, name, origin=np.zeros(3), space="absolute")
        assert L[j] >= L.mean() - 1e-9, name  # pick is not shorter than the average sample


def test_without_spread_rescaled_center_matches_nearest_to_mean():
    P = _cone([0.9, 1.0, 1.1, 1.0, 0.95], [0.0] * 5)  # one direction (eta = 0): no shrinkage to undo
    j = sd.pick(P, "RCM", origin=np.zeros(3), space="absolute")
    assert j in (1, 3)


def test_static_pool_falls_back_to_the_medoid():
    P = _cone([0.0] * 6, [0.0] * 6)
    P[2, :, 3] = 0.3  # orientation outlier while standing still
    for name in ("RCM", "SAM", "RCM+GRIP", "SAM+GRIP"):
        assert sd.pick(P, name, origin=np.zeros(3), space="absolute") == sd.pick(
            P, "medoid", origin=np.zeros(3), space="absolute"
        )


def test_gripper_vote_excludes_the_minority_closer():
    P, L = _geom()
    P[:, :, 6] = 1.0
    m = sd.pick(P, "medoid", origin=np.zeros(3), space="absolute")
    P[m, 4:, 6] = 0.0  # the medoid closes early, nobody else does
    for name in ("GRIP", "RCM+GRIP", "SAM+GRIP"):
        assert sd.pick(P, name, origin=np.zeros(3), space="absolute") != m, name


def test_off_majority():
    g = np.ones((5, 4), bool)
    g[1, 2] = False
    assert sd.off_majority(g, 1) and not sd.off_majority(g, 0)


def test_off_majority_can_skip_exact_ties():
    g = np.array([[1, 1], [1, 1], [0, 1], [0, 1]], bool)  # step 0 is a 2/2 tie, step 1 is unanimous
    assert sd.off_majority(g, 2) and not sd.off_majority(g, 2, skip_ties=True)


def test_rcm_is_invariant_to_the_scale_of_the_positions_without_rotation_spread():
    rng = np.random.default_rng(5)
    for _ in range(20):
        P = np.zeros((10, 8, 7))
        P[..., :3] = np.cumsum(rng.normal(0.01, 0.02, (10, 8, 3)), axis=1)
        Q = P.copy()
        Q[..., :3] *= 3.0
        assert sd.pick(P, "RCM", origin=np.zeros(3), space="absolute") == sd.pick(
            Q, "RCM", origin=np.zeros(3), space="absolute"
        )


def test_rcm_rotation_term_averages_over_the_other_samples():
    R = np.array([[0.0, 0.3, 0.6], [0.3, 0.0, 0.3], [0.6, 0.3, 0.0]])
    assert np.allclose(sd.mean_to_others(R), [0.45, 0.3, 0.45])
    assert sd.mean_to_others(np.zeros((1, 1))).tolist() == [0.0]


def test_rule():
    ok = {
        "robocasa_h50": {"path_ratio": 1.0, "R_rel": 0.8, "off_majority": 0.1},
        "robocasa_h25": {"path_ratio": 0.99, "R_rel": 0.8, "off_majority": 0.2},
        "vlabench_other9": {"path_ratio": 1.0, "R_rel": 0.78},
        "libero10": {"path_ratio": 1.0, "R_rel": 0.8},
    }
    ref = {"vlabench_other9": 0.77, "libero10": 0.79}
    assert sd.passes(ok, ref) == {"P1": True, "P2": True, "P3": True, "P4": True}
    bad = {**ok, "robocasa_h25": {"path_ratio": 0.9, "R_rel": 0.8, "off_majority": 0.3}}
    r = sd.passes(bad, ref)
    assert not r["P1"] and not r["P4"] and r["P2"] and r["P3"]


def test_grip_matches_ccs_gripper_vote():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "flowbased_aac"))
    from flowbased_aac.ccs import CCSConfig, select_chunk

    rng = np.random.default_rng(3)
    for _ in range(20):
        P = rng.normal(0, 0.05, (10, 8, 7))
        P[..., 3:6] *= 2
        P[..., 6] = (rng.random((10, 1)) < 0.6) * np.ones((1, 8)) + (rng.random((10, 8)) < 0.1)  # >= 0.1: open
        ref = select_chunk(P, 8, cfg=CCSConfig(lam=0.0, gripper_tol=1), action_space="absolute").index
        assert sd.pick(P, "GRIP", origin=np.zeros(3), space="absolute") == ref
