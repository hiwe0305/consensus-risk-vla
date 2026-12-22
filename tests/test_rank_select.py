import argparse
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "flowbased_aac"))
from flowbased_aac.ccs import VARIANTS, select_chunk  # noqa: E402
from flowbased_aac.ccs import select_keystone  # noqa: E402
from flowbased_aac.rank_select import consensus_order, select_nmedoid, select_rank  # noqa: E402
from flowbased_aac.vlabench import eval_vlabench as ev  # noqa: E402


def _samples(seed, n=20, h=10):
    rng = np.random.default_rng(seed)
    x = np.zeros((n, h, 7))
    x[..., :3] = np.cumsum(rng.normal(0, 0.01, size=(n, h, 3)), axis=1)
    x[..., 3:6] = rng.normal(0, 0.1, size=(n, h, 3))
    x[..., 6] = 1.0
    return x


def test_rank_zero_is_the_medoid_of_select_chunk():
    for seed in range(10):
        s = _samples(seed)
        assert select_rank(s, 8, 0)["index"] == select_chunk(s, 8, None, 0, VARIANTS["medoid"]).index


def test_order_is_a_permutation_and_last_is_farthest():
    s = _samples(3)
    s[7, :, :3] += 0.5  # one far outlier
    order = consensus_order(s, 8)
    assert sorted(order.tolist()) == list(range(20))
    assert order[-1] == 7 and select_rank(s, 8, 19)["index"] == 7


def test_rank_out_of_range_raises():
    with pytest.raises(ValueError):
        select_rank(_samples(0), 8, 20)


def test_arm_name_tags_the_rank():
    a = argparse.Namespace(
        select="rank",
        select_rank=17,
        fixed_horizon=8,
        n_samples=None,
        noise_scale=None,
        smooth_pos_max=None,
        rot_weight=None,
        no_xi=False,
        aac_selector=None,
        random_horizon_from=None,
    )
    assert ev.arm_name(a, "aac") == "rank17_h8"


def test_nmedoid_equals_keystone_when_unclustered():
    rng = np.random.default_rng(3)
    for seed in range(40):
        x = rng.normal(size=(20, 10, 7)) * 0.1
        ks = select_keystone(x)
        if not ks["ks_clustered"]:
            assert select_nmedoid(x)["index"] == ks["index"]


def test_nmedoid_is_global_flattened_medoid():
    x = np.zeros((5, 10, 7))
    x[1] += 0.01
    x[2] -= 0.01
    x[3] += 5
    x[4] -= 5
    assert select_nmedoid(x)["index"] == 0


def test_hot_arm_name():
    a = argparse.Namespace(
        n_samples=20,
        noise_scale=1.5,
        select="sample0",
        fixed_horizon=8,
        smooth_pos_max=None,
        rot_weight=None,
        select_rank=None,
    )
    assert ev.arm_name(a, "aac") == "hot150_h8"
    a.noise_scale = 0.5
    assert ev.arm_name(a, "aac") == "cold50_h8"
