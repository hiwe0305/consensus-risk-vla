"""Deterministic seeds derived from named parts (doc Algorithm 0 ``deterministic_seed``).

A seed depends only on its parts, never on call order or on a stateful RNG, so a branch gives the same result whether
it runs first or last (branch-order invariance, doc 9.4.2) and the same continuation repeat ``r`` gives every
candidate of a decision the same policy noise at the same continuation decision (common random numbers).
"""

from __future__ import annotations

import hashlib

SEED_BITS = 31  # fits jax.random.key (uint32) and numpy; positive int for msgpack


def deterministic_seed(*parts) -> int:
    text = "\x1f".join(str(p) for p in parts)
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little") % (1 << SEED_BITS)


def source_seed(base: int, episode_key: str, decision_index: int) -> int:
    """Policy seed of decision ``decision_index`` of the source (medoid_h8) rollout of one episode."""

    return deterministic_seed(base, "source", episode_key, decision_index)


def continuation_seed(base: int, decision_id: str, repeat: int, step_index: int) -> int:
    """Policy seed of the ``step_index``-th continuation decision of repeat ``repeat`` after ``decision_id``.

    Independent of the candidate: common random numbers across the candidates of one decision."""

    return deterministic_seed(base, "continuation", decision_id, repeat, step_index)
