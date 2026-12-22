import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "flowbased_aac"))
from flowbased_aac.groot import batching  # noqa: E402


def _request():
    rng = np.random.default_rng(0)
    return {
        "observation/image": rng.integers(0, 256, (256, 256, 3), dtype=np.uint8),
        "observation/wrist_image": rng.integers(0, 256, (256, 256, 3), dtype=np.uint8),
        "observation/state": rng.normal(size=8),
        "prompt": "put the bowl on the plate",
    }


def test_batch_repeats_one_observation_n_times_in_lerobot_layout():
    req = _request()
    b = batching.request_to_arrays(req, n=5)
    assert b["observation.images.image"].shape == (5, 3, 256, 256)
    assert b["observation.images.wrist_image"].shape == (5, 3, 256, 256)
    assert b["observation.images.image"].dtype == np.float32
    assert 0.0 <= b["observation.images.image"].min() and b["observation.images.image"].max() <= 1.0
    # channel-first copy of the client image (already rotated 180 degrees by the client, as LeRobot's LIBERO step does)
    np.testing.assert_allclose(
        b["observation.images.image"][3], req["observation/image"].transpose(2, 0, 1) / 255.0, rtol=0, atol=1e-6
    )
    assert b["observation.state"].shape == (5, 8) and b["observation.state"].dtype == np.float32
    assert b["task"] == ["put the bowl on the plate"] * 5


def test_response_has_client_shapes():
    actions = np.zeros((4, 16, 7), np.float32)
    norm = np.ones((4, 16, 7), np.float32)
    r = batching.response(actions, norm, infer_ms=12.5)
    assert r["actions"].shape == (4, 16, 7) and r["normalized_action"].shape == (4, 16, 7)
    assert r["policy_timing"]["infer_ms"] == 12.5


def test_repeat_batch_repeats_batch_one_arrays_and_recurses_into_dicts():
    feats = {
        "backbone_features": np.arange(6, dtype=np.float32).reshape(1, 2, 3),
        "embodiment_id": np.array([7]),
        "nested": {"mask": np.ones((1, 4), bool)},
        "tag": "libero_sim",
        "scalar": np.float32(2.0),
    }
    out = batching.repeat_batch(feats, 3)
    assert out["backbone_features"].shape == (3, 2, 3)
    np.testing.assert_array_equal(out["backbone_features"][2], feats["backbone_features"][0])
    assert out["embodiment_id"].tolist() == [7, 7, 7]
    assert out["nested"]["mask"].shape == (3, 4)
    assert out["tag"] == "libero_sim" and out["scalar"] == 2.0


def test_repeat_batch_refuses_a_batch_larger_than_one():
    import pytest

    with pytest.raises(ValueError):
        batching.repeat_batch({"x": np.zeros((2, 3))}, 4)
