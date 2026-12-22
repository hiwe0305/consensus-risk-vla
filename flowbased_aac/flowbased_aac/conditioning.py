"""Conditioning variants of a pi0.5 LIBERO request (Paper 2 gate G3): the same scene, a different conditioning.

FeCS-G2a: at a jam the 20 noise samples share one infeasible mode and the nearest feasible action lies ~5x the native
spread away. G3 asks whether changing what the policy is conditioned on (proprioception, wrist view, a shifted third
person view) opens a feasible mode that noise does not. Every variant keeps the request's keys and shapes.
"""

from __future__ import annotations

import numpy as np

SHIFT_PX, BACK_STEPS = 16, 40
VARIANTS = ("orig", "state_prev", "state_zero", "wrist_black", "wrist_prev", "agent_left", "agent_right")
IMG, WRIST, STATE = "observation/image", "observation/wrist_image", "observation/state"


def shift_image(img: np.ndarray, dx: int) -> np.ndarray:
    """Translate an (H, W, C) image by dx columns (positive: content moves right), edge columns repeated."""
    img = np.asarray(img)
    if dx == 0:
        return img.copy()
    pad = np.pad(img, ((0, 0), (abs(dx), abs(dx)), (0, 0)), mode="edge")
    start = abs(dx) - dx
    return np.ascontiguousarray(pad[:, start : start + img.shape[1]])


def variant(req: dict, prev: dict, name: str) -> dict:
    """``req``: the request at the jam onset e; ``prev``: the request built from the observation at e - BACK_STEPS."""
    out = dict(req)
    if name == "orig":
        pass
    elif name == "state_prev":
        out[STATE] = np.asarray(prev[STATE]).copy()
    elif name == "state_zero":
        out[STATE] = np.zeros_like(np.asarray(req[STATE]))
    elif name == "wrist_black":
        out[WRIST] = np.zeros_like(np.asarray(req[WRIST]))
    elif name == "wrist_prev":
        out[WRIST] = np.asarray(prev[WRIST]).copy()
    elif name == "agent_left":
        out[IMG] = shift_image(req[IMG], -SHIFT_PX)
    elif name == "agent_right":
        out[IMG] = shift_image(req[IMG], SHIFT_PX)
    else:
        raise ValueError(f"unknown variant {name!r}")
    return out
