"""Client side of the ``oatu`` server: seeded N-sample inference, medoid selection, smoke-subset candidate roles.

The medoid is ``ccs.select_chunk(samples, h, None, 0, VARIANTS["medoid"])`` on the absolute VLABench actions, i.e.
exactly the call of the evaluator's ``--select medoid`` arm (ccs.py is not modified; doc Algorithm 1).
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Dict, List, Optional

import numpy as np

from flowbased_aac.ccs import VARIANTS, _pose_distance, select_chunk
from flowbased_aac.oatu.flow_server import SEED_KEY, TAU_KEY
from flowbased_aac.oatu.seeding import deterministic_seed

MEDOID_ROT_WEIGHT = VARIANTS["medoid"].rot_weight  # 0.05 m per rad (ccs default)


class ServerError(RuntimeError):
    """Policy server failure (connection, OOM). Never recorded as a branch outcome."""


@dataclass
class SampleReply:
    seed: int
    samples: np.ndarray  # (N, H, 7) absolute actions (evaluator units)
    normalized: np.ndarray  # (N, H, 32) raw network output (normalized model space)
    noise: Optional[np.ndarray]  # (N, H, 32) initial flow noise
    x_tau: Optional[np.ndarray]
    v_tau: Optional[np.ndarray]
    mu_tau: Optional[np.ndarray]
    capture: Dict[str, float]
    infer_ms: float
    roundtrip_ms: float


class SeededSampler:
    """Wraps an openpi websocket client (or the synthetic client) of a server in mode ``oatu``."""

    def __init__(self, client):
        self.client = client
        self.metadata = dict(client.get_server_metadata() or {})
        if self.metadata.get("mode") != "oatu":
            raise ValueError(f"OATU needs a server in mode 'oatu', got mode={self.metadata.get('mode')!r}")
        self.n = int(self.metadata.get("n_samples", 20))

    def sample(self, request: dict, seed: int, capture_tau: Optional[float] = None) -> SampleReply:
        req = dict(request)
        req[SEED_KEY] = int(seed)
        if capture_tau is not None:
            req[TAU_KEY] = float(capture_tau)
        t = time.perf_counter()
        try:
            rep = self.client.infer(req)
        except Exception as exc:
            raise ServerError(f"{type(exc).__name__}: {exc}") from exc
        rt = 1000 * (time.perf_counter() - t)
        if int(rep.get("oatu/seed_used", -2)) != int(seed):
            raise ServerError(f"server ignored the seed (seed_used={rep.get('oatu/seed_used')}, sent {seed})")
        samples = np.asarray(rep["actions"], dtype=np.float64)
        if samples.ndim != 3 or samples.shape[0] != self.n or samples.shape[2] < 7 or not np.all(np.isfinite(samples)):
            raise ServerError(f"bad actions {samples.shape}")
        get = lambda k: None if k not in rep else np.asarray(rep[k], dtype=np.float32)
        cap = {
            k.split("/", 1)[1]: float(rep[k])
            for k in ("oatu/capture_t_openpi", "oatu/capture_step", "oatu/capture_tau")
            if k in rep
        }
        return SampleReply(
            seed=int(seed),
            samples=samples[..., :7],
            normalized=get("normalized_action"),
            noise=get("oatu/noise"),
            x_tau=get("oatu/x_tau"),
            v_tau=get("oatu/v_tau"),
            mu_tau=get("oatu/mu_tau"),
            capture=cap,
            infer_ms=float((rep.get("policy_timing") or {}).get("infer_ms", rt)),
            roundtrip_ms=rt,
        )


def medoid_select(samples: np.ndarray, h: int):
    """(index, D) with D_j = mean pose distance of candidate j to the others over the first h actions."""

    res = select_chunk(np.asarray(samples, dtype=np.float64), h, None, 0, VARIANTS["medoid"])
    return int(res.index), np.asarray(res.consensus, dtype=np.float64)


def pairwise_distance(samples: np.ndarray, h: int) -> np.ndarray:
    pre = np.asarray(samples, dtype=np.float64)[:, :h, :7]
    return _pose_distance(pre[:, None], pre[None, :], MEDOID_ROT_WEIGHT, "euler")


def two_medoids(dist: np.ndarray, first: int, iters: int = 20) -> np.ndarray:
    """2-medoids (PAM-style alternation) seeded at ``first`` and the point farthest from it; returns labels (N,)."""

    n = dist.shape[0]
    if n < 2:
        return np.zeros(n, dtype=int)
    meds = [int(first), int(np.argmax(dist[first]))]
    labels = np.argmin(dist[:, meds], axis=1)
    for _ in range(iters):
        new = []
        for c in range(2):
            members = np.flatnonzero(labels == c)
            if members.size == 0:
                new.append(meds[c])
                continue
            new.append(int(members[np.argmin(dist[np.ix_(members, members)].sum(axis=1))]))
        new_labels = np.argmin(dist[:, new], axis=1)
        if new == meds and np.array_equal(new_labels, labels):
            break
        meds, labels = new, new_labels
    return labels


def candidate_roles(samples: np.ndarray, h: int, medoid: int, n_random: int, seed: int) -> Dict[int, List[str]]:
    """Debug subset of 4-6 candidates (doc E1 pilot): medoid, sample0, second_mode, outlier, + n_random random ones.

    second_mode = 2-medoids medoid of the cluster that does not contain the overall medoid; outlier = largest mean
    distance to the others. Several roles can fall on one candidate. NOT an N=20 oracle set."""

    n = samples.shape[0]
    dist = pairwise_distance(samples, h)
    roles: Dict[int, List[str]] = {}
    add = lambda j, r: roles.setdefault(int(j), []).append(r)
    add(medoid, "medoid")
    add(0, "sample0")
    if n > 1:
        labels = two_medoids(dist, medoid)
        other = np.flatnonzero(labels != labels[medoid])
        if other.size:
            add(other[np.argmin(dist[np.ix_(other, other)].sum(axis=1))], "second_mode")
        add(int(np.argmax(dist.sum(axis=1))), "outlier")
    rest = [j for j in range(n) if j not in roles]
    rng = np.random.default_rng(deterministic_seed(seed, "random_roles"))
    for j in rng.permutation(rest)[:n_random]:
        add(j, "random")
    return {j: roles[j] for j in sorted(roles)}


def mode_ids(samples: np.ndarray, h: int, medoid: int) -> np.ndarray:
    """2-medoids labels with the medoid's cluster as mode 0 (descriptive only)."""

    labels = two_medoids(pairwise_distance(samples, h), medoid)
    return (labels != labels[medoid]).astype(int)
