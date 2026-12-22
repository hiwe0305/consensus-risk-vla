"""X2: request <-> batch conversion for the GR00T N1.7 LIBERO server (numpy only, testable without the model).

The LIBERO client (eval_libero.py) sends OpenPI-style requests: both camera images already rotated by 180 degrees and
the 8-D state (eef position, axis-angle, gripper qpos) -- the same transformation LeRobot's LiberoProcessorStep applies
before GR00T. Repeating one observation N times gives N independent flow samples (the initial noise is drawn per
batch element in GR00T's action head).
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any, Dict

import numpy as np


def _chw(img: np.ndarray, n: int) -> np.ndarray:
    x = np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255.0
    return np.ascontiguousarray(np.broadcast_to(x, (n, *x.shape)))


def request_to_arrays(req: Dict, n: int) -> Dict:
    state = np.asarray(req["observation/state"], dtype=np.float32).reshape(1, -1)
    return {
        "observation.images.image": _chw(req["observation/image"], n),
        "observation.images.wrist_image": _chw(req["observation/wrist_image"], n),
        "observation.state": np.ascontiguousarray(np.repeat(state, n, axis=0)),
        "task": [str(req["prompt"])] * n,
    }


def response(actions: np.ndarray, normalized: np.ndarray, infer_ms: float) -> Dict:
    return {
        "actions": np.asarray(actions, dtype=np.float32),
        "normalized_action": np.asarray(normalized, dtype=np.float32),
        "policy_timing": {"infer_ms": float(infer_ms)},
    }


def repeat_batch(x: Any, n: int) -> Any:
    """Repeat every batch-first array of batch size 1 n times along dim 0 (torch tensors or numpy arrays), recursing
    into mappings (dict, transformers BatchFeature). Used to run GR00T's VLM backbone once per observation and give the
    flow-matching action head n copies of its features: the head then draws n independent initial noises. Scalars and
    non-arrays are returned unchanged; a batch dimension other than 1 is an error (the shared pass must be batch 1)."""
    if isinstance(x, Mapping):
        out = copy.copy(x)
        for k in list(x.keys()):
            out[k] = repeat_batch(x[k], n)
        return out
    shape = getattr(x, "shape", None)
    if shape is None or len(shape) == 0:
        return x
    if shape[0] != 1:
        raise ValueError(f"repeat_batch expects batch size 1, got shape {tuple(shape)}")
    if hasattr(x, "repeat_interleave"):  # torch
        return x.repeat_interleave(n, dim=0)
    return np.repeat(x, n, axis=0)
