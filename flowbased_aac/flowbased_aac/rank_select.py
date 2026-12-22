"""Consensus-rank selector (M2, results/experiments.json): execute the sample of a given rank in the medoid's ordering.

Rank 0 is the medoid of ccs.select_chunk(..., VARIANTS["medoid"]) (same distance: end-effector position + 0.05 m/rad x
rotation, mean over the first h steps; ties -> lowest index); rank N-1 is the sample farthest from the others. M2 runs
rank 17 of 20, whose held-out risk lies beyond the range the risk--success relation was fitted on. Kept out of ccs.py,
whose sha1 is registered.

K3: select_nmedoid = the global medoid in the policy's normalised action space (flattened L2 over the whole chunk), i.e.
KeyStone (ccs.select_keystone) without its dominant-mode clustering: separates KeyStone's metric from its clustering.
"""

from __future__ import annotations

from typing import Dict

import numpy as np

from flowbased_aac.ccs import _pose_distance, _validate

ROT_WEIGHT = 0.05


def consensus_order(samples: np.ndarray, h: int, rot_weight: float = ROT_WEIGHT) -> np.ndarray:
    """Indices of the samples from most to least central (sum of distances to the others, stable on ties)."""
    x = _validate(samples)
    h = int(max(1, min(h, x.shape[1])))
    pre = x[:, :h]
    total = _pose_distance(pre[:, None], pre[None], rot_weight, "euler").sum(axis=1)
    return np.argsort(total, kind="stable")


def select_rank(samples: np.ndarray, h: int, rank: int, rot_weight: float = ROT_WEIGHT) -> Dict[str, int]:
    order = consensus_order(samples, h, rot_weight)
    if not 0 <= rank < len(order):
        raise ValueError(f"rank {rank} outside 0..{len(order) - 1}")
    return {"index": int(order[rank]), "medoid": int(order[0]), "rank": int(rank)}


def select_nmedoid(normalized: np.ndarray) -> Dict[str, int]:
    """Global medoid under flattened L2 in the normalised space (KeyStone's metric and its unimodal branch)."""
    x = _validate(normalized)
    x = x.reshape(len(x), -1)
    d = np.linalg.norm(x[:, None] - x[None], axis=-1)
    return {"index": int(np.argmin(d.sum(axis=1)))}
