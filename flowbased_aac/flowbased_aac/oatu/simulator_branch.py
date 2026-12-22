"""Full VLABench snapshot / restore (doc module M0, Algorithm 4, tests 9.4).

What a VLABench decision state consists of (audited 2026-11-22, VLABench dm_env.py / dm_task.py, dm_control composer):

  MuJoCo     the complete integration state ``mj_getState(mjSTATE_INTEGRATION)``: time, qpos, qvel, act, warm-start
             accelerations, ctrl, applied forces, mocap, eq_active, userdata. ``physics.get_state()`` (what the old
             state banks stored) is only qpos/qvel/act and does NOT reproduce the solver warm start.
  task       Python state updated in ``after_step`` (run_mode="eval"): ``intention_distance`` (running minimum of the
             end-effector distance per entity) and ``target_is_grasped`` (sticky flags, half of ``get_task_progress``).
  env        ``LM4ManipDMEnv.timestep`` and composer's ``_reset_next_step`` (True after a terminal step).
  RNGs       Python ``random`` (``task.get_instruction`` samples from the instruction list at every observation),
             global numpy, composer's ``_random_state`` (handed to task hooks).
  controller none: an action is an absolute target -> IK on a copy of the physics -> joint position targets written
             to ``ctrl`` in ``before_step``; ``ctrl`` is zeroed in ``after_step``. Nothing persists between steps.

``restore`` sets all of it, recomputes derived quantities with ``mj_forward`` and verifies the state hash; any
mismatch raises :class:`RestoreError` (the doc's blocker condition: never branch from an incomplete restore).
"""

from __future__ import annotations

import base64
import copy
from dataclasses import dataclass, field
import hashlib
import json
import random
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np

TASK_STATE_ATTRS = ("intention_distance", "target_is_grasped")


class RestoreError(RuntimeError):
    """Restored state differs from the snapshot (incomplete restore or a different model)."""


@dataclass
class SimSnapshot:
    mj_state: np.ndarray
    mj_spec: int
    timestep: int
    reset_next_step: bool
    task_state: Dict[str, Any]
    py_random: Any
    np_random: Any
    env_random: Any
    model_signature: str
    state_hash: str
    meta: Dict[str, Any] = field(default_factory=dict)

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        payload = {
            "__sim_snapshot_v2__": True,
            "mj_state": _encode_obj(self.mj_state),
            "mj_spec": int(self.mj_spec),
            "timestep": int(self.timestep),
            "reset_next_step": bool(self.reset_next_step),
            "task_state": _encode_obj(self.task_state),
            "py_random": _encode_obj(self.py_random),
            "np_random": _encode_obj(self.np_random),
            "env_random": _encode_obj(self.env_random),
            "model_signature": str(self.model_signature),
            "state_hash": str(self.state_hash),
            "meta": _encode_obj(self.meta),
        }
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        tmp.replace(path)

    @staticmethod
    def load(path: Path) -> "SimSnapshot":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not data.get("__sim_snapshot_v2__"):
            raise TypeError(f"{path} is not a SimSnapshot")
        return SimSnapshot(
            mj_state=_decode_obj(data["mj_state"]),
            mj_spec=int(data["mj_spec"]),
            timestep=int(data["timestep"]),
            reset_next_step=bool(data["reset_next_step"]),
            task_state=_decode_obj(data["task_state"]),
            py_random=_decode_obj(data["py_random"]),
            np_random=_decode_obj(data["np_random"]),
            env_random=_decode_obj(data["env_random"]),
            model_signature=str(data["model_signature"]),
            state_hash=str(data["state_hash"]),
            meta=_decode_obj(data["meta"]),
        )


def _encode_obj(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        arr = np.ascontiguousarray(obj)
        return {
            "__ndarray__": True,
            "dtype": str(arr.dtype),
            "shape": list(arr.shape),
            "data": base64.b64encode(arr.tobytes()).decode("ascii"),
        }
    if isinstance(obj, tuple):
        return {"__tuple__": [_encode_obj(x) for x in obj]}
    if isinstance(obj, list):
        return [_encode_obj(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): _encode_obj(v) for k, v in obj.items()}
    raise TypeError(f"Unsupported snapshot object type: {type(obj)!r}")


def _decode_obj(obj: Any) -> Any:
    if isinstance(obj, list):
        return [_decode_obj(x) for x in obj]
    if isinstance(obj, dict):
        if obj.get("__ndarray__"):
            raw = base64.b64decode(obj["data"])
            return np.frombuffer(raw, dtype=np.dtype(obj["dtype"])).reshape(obj["shape"]).copy()
        if "__tuple__" in obj and len(obj) == 1:
            return tuple(_decode_obj(x) for x in obj["__tuple__"])
        return {k: _decode_obj(v) for k, v in obj.items()}
    return obj


def _json_default(x):
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    raise TypeError(type(x))


def hash_state(mj_state: np.ndarray, timestep: int, task_state: Dict[str, Any]) -> str:
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(mj_state, dtype=np.float64).tobytes())
    h.update(str(int(timestep)).encode())
    h.update(json.dumps(task_state, sort_keys=True, default=_json_default).encode())
    return h.hexdigest()[:24]


def model_signature(physics) -> str:
    """Hash of the compiled model's sizes and the arrays that define the scene (layout, masses, sizes, gains)."""

    m = physics.model
    h = hashlib.sha256()
    for n in ("nq", "nv", "nu", "na", "nbody", "ngeom", "neq", "nmocap"):
        h.update(f"{n}={int(getattr(m, n))};".encode())
    for n in (
        "body_pos",
        "body_quat",
        "body_mass",
        "geom_size",
        "geom_pos",
        "geom_friction",
        "actuator_gainprm",
        "actuator_biasprm",
        "qpos0",
        "opt.timestep",
    ):
        obj = m
        for part in n.split("."):
            obj = getattr(obj, part)
        h.update(np.ascontiguousarray(np.asarray(obj, dtype=np.float64)).tobytes())
    return h.hexdigest()[:24]


def _mj_spec():
    import mujoco

    return int(mujoco.mjtState.mjSTATE_INTEGRATION)


def get_mj_state(physics, spec: Optional[int] = None) -> np.ndarray:
    import mujoco

    spec = _mj_spec() if spec is None else spec
    m, d = physics.model.ptr, physics.data.ptr
    out = np.empty(mujoco.mj_stateSize(m, spec), dtype=np.float64)
    mujoco.mj_getState(m, d, out, spec)
    return out


class SnapshotMixin:
    """Snapshot / restore / hashes for an object exposing ``self.env`` (a VLABench ``LM4ManipDMEnv``)."""

    def _task_state(self) -> Dict[str, Any]:
        task = self.env.task
        return {a: copy.deepcopy(getattr(task, a)) for a in TASK_STATE_ATTRS if hasattr(task, a)}

    def state_hash(self) -> str:
        return hash_state(get_mj_state(self.env.physics), self.env.timestep, self._task_state())

    def model_signature(self) -> str:
        return model_signature(self.env.physics)

    def capture_snapshot(self, **meta) -> SimSnapshot:
        e = self.env
        if getattr(e, "_reset_next_step", False):
            raise RuntimeError("cannot snapshot a terminal state (the next step would reset the episode)")
        spec = _mj_spec()
        mj_state = get_mj_state(e.physics, spec)
        task_state = self._task_state()
        return SimSnapshot(
            mj_state=mj_state,
            mj_spec=spec,
            timestep=int(e.timestep),
            reset_next_step=False,
            task_state=task_state,
            py_random=random.getstate(),
            np_random=np.random.get_state(),
            env_random=e._random_state.get_state(),
            model_signature=self.model_signature(),
            state_hash=hash_state(mj_state, e.timestep, task_state),
            meta=dict(meta),
        )

    def restore_snapshot(self, snap: SimSnapshot) -> str:
        import mujoco

        e = self.env
        sig = self.model_signature()
        if sig != snap.model_signature:
            raise RestoreError(f"model signature {sig} != snapshot {snap.model_signature} (different scene/episode)")
        state = np.asarray(snap.mj_state, dtype=np.float64)
        mujoco.mj_setState(e.physics.model.ptr, e.physics.data.ptr, state, snap.mj_spec)
        e.physics.forward()  # derived quantities (xpos, contacts) for rendering / IK before the first step
        # mj_forward overwrites qacc_warmstart with the new solution; dm_control's step (mj_step2 then mj_step1) left
        # the warm start of the previous mj_step2 in place, so set the integration state again (qpos/qvel unchanged,
        # derived quantities stay valid; mj_step2 recomputes the acceleration stage from scratch)
        mujoco.mj_setState(e.physics.model.ptr, e.physics.data.ptr, state, snap.mj_spec)
        e.timestep = int(snap.timestep)
        e._reset_next_step = bool(snap.reset_next_step)
        for k, v in snap.task_state.items():
            setattr(e.task, k, copy.deepcopy(v))
        random.setstate(snap.py_random)
        np.random.set_state(snap.np_random)
        e._random_state.set_state(snap.env_random)
        got = self.state_hash()
        if got != snap.state_hash:
            raise RestoreError(f"state hash after restore {got} != snapshot {snap.state_hash}")
        return got

    def offline_strata(self, policy_state: Sequence[float]) -> Dict[str, Any]:
        """Stratification labels for E1 sampling/reporting. Uses privileged simulator state: OFFLINE ONLY."""

        e, task = self.env, self.env.task
        out: Dict[str, Any] = {"gripper_open_cmd_state": bool(float(policy_state[6]) >= 0.1)}
        try:
            out["progress"] = round(float(e.get_task_progress()), 4)
        except Exception:
            out["progress"] = None
        grasped = getattr(task, "target_is_grasped", {}) or {}
        out["target_grasped_ever"] = bool(any(grasped.values()))
        try:
            target = task.target_entity[-1] if isinstance(task.target_entity, list) else task.target_entity
            ee = np.asarray(task.robot.get_end_effector_pos(e.physics), dtype=np.float64)
            obj = np.asarray(task.entities[target].get_xpos(e.physics), dtype=np.float64)
            out["ee_target_dist"] = round(float(np.linalg.norm(ee - obj)), 4)
            out["target_grasped_now"] = bool(task.entities[target].is_grasped(e.physics, task.robot))
        except Exception:
            out["ee_target_dist"], out["target_grasped_now"] = None, None
        out["phase"] = phase_label(out)
        return out

    def scan_simple_task_attrs(self) -> Dict[str, Any]:
        """Plain-data attributes of the task (for the E0 check that no uncaptured Python state changes in steps)."""

        out = {}
        for k, v in vars(self.env.task).items():
            if isinstance(v, (bool, int, float, str)) or (
                isinstance(v, dict) and all(isinstance(x, (bool, int, float, str)) for x in v.values())
            ):
                out[k] = copy.deepcopy(v)
        return out


def phase_label(s: Dict[str, Any], near: float = 0.06) -> str:
    """Locked phase rule (offline only): approach / pre_contact / grasp_or_transfer / completing.

    completing: progress >= 0.5 and the target is not held (placed or released after a grasp); grasp_or_transfer: the
    target is held now; pre_contact: end effector within ``near`` m of the target; approach: everything else."""

    if s.get("target_grasped_now"):
        return "grasp_or_transfer"
    if (s.get("progress") or 0.0) >= 0.5:
        return "completing"
    d = s.get("ee_target_dist")
    if d is not None and d < near:
        return "pre_contact"
    return "approach"


def make_vlabench_env_class():
    """``VLABenchEnv`` (the evaluator's wrapper, unchanged) + snapshot methods. Imported lazily (.venv-vlabench)."""

    from flowbased_aac.vlabench.eval_vlabench import VLABenchEnv

    class SnapshotVLABenchEnv(SnapshotMixin, VLABenchEnv):
        pass

    return SnapshotVLABenchEnv
