"""Immutable records of the E1 data contract (doc section 5) and an append-only JSONL store with unique keys.

Scalar fields live in JSONL files (``decisions.jsonl``, ``candidates.jsonl``, ``outcomes.jsonl``); the arrays of a
decision (candidate actions, flow states, initial noise) live in ``candidates/<file_key>.npz`` and the simulator
snapshot in ``snapshots/<file_key>.pkl`` (offline only, never an input of a selector).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Type, TypeVar

ACTION_SPACES = ("absolute", "libero_delta")
FLOW_TIME_CONVENTIONS = ("noise_to_data", "data_to_noise")
SPLITS = ("train", "val", "test", "unassigned")


@dataclass(frozen=True)
class DecisionRecord:
    decision_id: str
    source_episode_id: str
    task_id: str
    track_or_suite: str
    initial_seed: int
    decision_step: int
    decision_index: int
    source_policy: str
    checkpoint_id: str
    env_version: str
    controller_type: str
    observation_ref: Optional[str]
    simulator_snapshot_ref: str
    snapshot_hash: str
    model_signature: str
    action_space: str
    H: int
    h: int
    N: int
    tau: Optional[float]
    action_normalization_id: str
    flow_time_convention: str
    outcome_protocol_id: str
    policy_seed: int
    max_episode_steps: int
    medoid_index: int
    split: str = "unassigned"
    # offline-only stratification labels (may use privileged simulator state; never selector inputs)
    strata: Dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        _require(self.action_space in ACTION_SPACES, f"action_space {self.action_space!r}")
        _require(
            self.flow_time_convention in FLOW_TIME_CONVENTIONS, f"flow_time_convention {self.flow_time_convention!r}"
        )
        _require(self.split in SPLITS, f"split {self.split!r}")
        _require(1 <= self.h <= self.H, f"h={self.h} outside [1, H={self.H}]")
        _require(self.N >= 1 and 0 <= self.medoid_index < self.N, f"medoid_index {self.medoid_index} / N {self.N}")
        _require(self.tau is None or 0.0 < self.tau < 1.0, f"tau={self.tau} must be in (0, 1)")
        _require(0 <= self.decision_step < self.max_episode_steps, "decision_step outside the episode")

    @property
    def key(self) -> Tuple:
        return (self.decision_id,)


@dataclass(frozen=True)
class CandidateRecord:
    decision_id: str
    candidate_index: int  # 0..N-1, order of the sampler output; never reordered
    initial_flow_noise_seed: int  # the decision's sampler seed; candidate j = row j of the (N, H, d) noise draw
    arrays_ref: str  # npz with action_raw [N,H,32], action_exec [N,H,7], x_tau / v_tau / mu_tau, noise
    medoid_distance: float  # mean pose distance to the other N-1 candidates over the executed prefix (D_j)
    is_medoid: bool
    roles: Tuple[str, ...]  # smoke-subset roles: medoid / sample0 / second_mode / outlier / random
    mode_id: Optional[int] = None
    # filled only in later phases (E2+); kept here so the schema is stable
    flow_trace_raw: Optional[float] = None
    impact_diag_raw: Optional[float] = None
    impact_full_raw: Optional[float] = None
    impact_cross_raw: Optional[float] = None
    critic_score: Optional[float] = None
    critic_version: Optional[str] = None
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        _require(self.candidate_index >= 0, "candidate_index < 0")
        _require(math.isfinite(self.medoid_distance), "medoid_distance not finite")

    @property
    def key(self) -> Tuple:
        return (self.decision_id, self.candidate_index)


@dataclass(frozen=True)
class BranchOutcome:
    decision_id: str
    candidate_index: int
    continuation_seed: int  # repeat id r (the per-step policy seeds derive from it, see seeding.py)
    protocol_id: str
    snapshot_restore_hash: str
    executed_h: int  # candidate actions actually executed (< h only if the task ended earlier)
    evaluation_horizon_T: int  # absolute control step at which every branch of this decision is evaluated
    continuation_policy_id: str
    terminal_success: Optional[bool]
    task_progress: Optional[float]
    intention_score: Optional[float]
    end_step: Optional[int]
    n_continuation_decisions: int
    post_h_state: Optional[List[float]]  # policy state (7,) right after the candidate's h actions
    final_state_hash: Optional[str]
    branch_valid: bool
    error_reason: Optional[str]
    wall_s: float = 0.0
    subgoal_progress: Optional[float] = None
    collision_count: Optional[int] = None
    grasp_success: Optional[bool] = None
    # per observation [kind "D"/"C", physics hash, image hash, prompt, reply hash]; used by the replay/invariance checks
    obs_trace: Optional[List[list]] = None

    def validate(self) -> None:
        if self.branch_valid:
            _require(self.terminal_success is not None, "valid branch without terminal_success")
            _require(self.error_reason is None, "valid branch with an error_reason")
        else:
            _require(self.error_reason, "invalid branch without error_reason")

    @property
    def key(self) -> Tuple:
        return (self.decision_id, self.candidate_index, self.continuation_seed, self.protocol_id)


R = TypeVar("R", DecisionRecord, CandidateRecord, BranchOutcome)


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def _to_json(rec) -> str:
    return json.dumps(asdict(rec), sort_keys=True, allow_nan=False)


def _from_dict(cls: Type[R], d: Dict[str, Any]) -> R:
    names = {f.name for f in fields(cls)}
    unknown = set(d) - names
    if unknown:
        raise ValueError(f"{cls.__name__}: unknown fields {sorted(unknown)}")
    if cls is CandidateRecord and "roles" in d:
        d = dict(d, roles=tuple(d["roles"]))
    return cls(**d)


class RecordStore:
    """Append-only JSONL file of one record type; refuses duplicate keys (doc 5.3 unique constraint)."""

    def __init__(self, path: Path, cls: Type[R]):
        self.path, self.cls = Path(path), cls
        self._keys = {r.key for r in self.read()}

    def read(self) -> List[R]:
        if not self.path.exists():
            return []
        out = []
        for n, line in enumerate(self.path.read_text().splitlines()):
            if not line.strip():
                continue
            try:
                out.append(_from_dict(self.cls, json.loads(line)))
            except json.JSONDecodeError:  # torn last line of an interrupted run: ignore, it will be redone
                if n != len(self.path.read_text().splitlines()) - 1:
                    raise
        return out

    def __contains__(self, key: Tuple) -> bool:
        return key in self._keys

    def append(self, rec: R) -> None:
        if not isinstance(rec, self.cls):
            raise TypeError(f"expected {self.cls.__name__}, got {type(rec).__name__}")
        rec.validate()
        if rec.key in self._keys:
            raise KeyError(f"duplicate {self.cls.__name__} key {rec.key}")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a") as handle:
            handle.write(_to_json(rec) + "\n")
        self._keys.add(rec.key)

    def extend(self, recs: Iterable[R]) -> None:
        for r in recs:
            self.append(r)


def file_key(decision_id: str) -> str:
    """Filesystem-safe name of a decision id."""

    return decision_id.replace("/", "_").replace(":", "__")


def episode_key(track: str, task: str, episode: int) -> str:
    return f"{track}/{task}/ep{episode:02d}"


def make_decision_id(protocol: str, track: str, task: str, episode: int, decision_index: int) -> str:
    return f"{protocol}:{episode_key(track, task, episode)}/d{decision_index:03d}"


def assign_splits(episode_ids: Sequence[str], fractions=(0.6, 0.2, 0.2), seed: int = 0) -> Dict[str, str]:
    """Split by source episode (never by candidate row, doc 5.3): deterministic hash order, then fractions."""

    from flowbased_aac.oatu.seeding import deterministic_seed

    if abs(sum(fractions) - 1.0) > 1e-9:
        raise ValueError("fractions must sum to 1")
    uniq = sorted(set(episode_ids), key=lambda e: (deterministic_seed(seed, "split", e), e))
    n = len(uniq)
    a = int(round(fractions[0] * n))
    b = a + int(round(fractions[1] * n))
    return {e: ("train" if i < a else "val" if i < b else "test") for i, e in enumerate(uniq)}
