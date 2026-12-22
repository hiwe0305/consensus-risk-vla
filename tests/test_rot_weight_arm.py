import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "flowbased_aac"))
from flowbased_aac.vlabench import eval_vlabench as ev  # noqa: E402
from flowbased_aac.ccs import VARIANTS  # noqa: E402


def _args(**kw):
    base = dict(
        select="medoid",
        fixed_horizon=8,
        n_samples=None,
        noise_scale=None,
        smooth_pos_max=None,
        rot_weight=None,
        no_xi=False,
        aac_selector=None,
        random_horizon_from=None,
    )
    base.update(kw)
    return argparse.Namespace(**base)


def test_arm_name_tags_rot_weight_in_mm_per_rad():
    assert ev.arm_name(_args(rot_weight=0.0), "aac") == "medoidw0_h8"
    assert ev.arm_name(_args(rot_weight=0.01), "aac") == "medoidw10_h8"
    assert ev.arm_name(_args(rot_weight=0.2), "aac") == "medoidw200_h8"
    assert ev.arm_name(_args(), "aac") == "medoid_h8"  # default unchanged


def test_medoid_config_changes_only_rot_weight():
    cfg = ev.selector_config("medoid", 0.2)
    ref = VARIANTS["medoid"]
    assert cfg.rot_weight == 0.2 and cfg.lam == ref.lam and cfg.gripper_tol == ref.gripper_tol
    assert ev.selector_config("medoid", None) is ref


def test_position_only_medoid_ignores_rotation():
    # two clusters in position; rotations differ wildly inside the position-central sample
    rng = np.random.default_rng(0)
    s = np.zeros((5, 10, 7))
    s[:, :, :3] = rng.normal(0, 0.001, (5, 10, 3))
    s[0, :, :3] = 0.0
    s[0, :, 3:6] = 3.0  # sample 0: central in position, far in rotation
    from flowbased_aac.ccs import select_chunk

    assert select_chunk(s, 8, None, 0, ev.selector_config("medoid", 0.0)).index == 0
    assert select_chunk(s, 8, None, 0, ev.selector_config("medoid", 0.05)).index != 0


def test_rot_weight_rejected_outside_medoid():
    import pytest

    with pytest.raises(ValueError):
        ev.validate_rot_weight("sample0", 0.01, None)
    with pytest.raises(ValueError):
        ev.validate_rot_weight("medoid", 0.01, 0.5)  # not combined with cold sampling
    with pytest.raises(ValueError):
        ev.validate_rot_weight("medoid", -0.1, None)
    ev.validate_rot_weight("medoid", 0.0, None)
    ev.validate_rot_weight("sample0", None, 0.5)
