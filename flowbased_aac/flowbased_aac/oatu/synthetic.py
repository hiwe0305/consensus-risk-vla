"""CPU stand-ins for dry runs and tests: an env with full snapshot support and a seeded ``oatu`` client.

The synthetic task has candidate-dependent outcomes, so the E1 pipeline produces non-trivial headroom: the arm moves
toward GOAL; success = gripper closed within ``tol`` of GOAL; closing the gripper far from the goal sets a sticky
``dropped`` flag (Python-side task state, like VLABench's ``target_is_grasped``) after which success is impossible.
A per-step process noise from the env's own RandomState tests that RNG state is restored too.
"""

from __future__ import annotations

import copy
import hashlib
import json
from typing import Any, Dict, Sequence

import numpy as np

from flowbased_aac.oatu.simulator_branch import RestoreError, SimSnapshot, phase_label

GOAL = np.array([0.25, 0.10, 0.30])
START = np.array([0.0, 0.2, 0.4, 3.1, 0.0, -1.6, 1.0])
SYN_ROBOT_FRAME = np.array([0.0, -0.4, 0.78])


class SyntheticSnapEnv:
    def __init__(self, task: str = "synthetic", episode_config: Any = None, tol: float = 0.03, noise: float = 0.002):
        seed = int((episode_config or {}).get("seed", 0)) if isinstance(episode_config, dict) else 0
        self.tol, self.noise = tol, noise
        self.t, self.state, self.dropped, self.best_dist = 0, START.copy(), False, float("inf")
        self.rng = np.random.RandomState(seed)
        self.state[:3] += self.rng.uniform(-0.03, 0.03, 3)
        self.timestep = 0

    def observe(self, cameras=(0, 1, 2, 3)):
        from flowbased_aac.vlabench import common

        quat = common.euler_xyz_to_quat_wxyz(self.state[3:6])
        ee = np.concatenate([self.state[:3] + SYN_ROBOT_FRAME, quat, [self.state[6]]])
        return np.zeros((4, 8, 8, 3), np.uint8), ee, "synthetic instruction"

    def _dist(self) -> float:
        return float(np.linalg.norm(self.state[:3] - GOAL))

    def step(self, action) -> bool:
        a = np.asarray(action, dtype=np.float64)
        self.t += 1
        self.timestep += 1
        self.state = a.copy()
        self.state[:3] += self.rng.normal(0.0, self.noise, 3)
        d = self._dist()
        self.best_dist = min(self.best_dist, d)
        closed = a[6] < 0.1
        if closed and d > 3 * self.tol:
            self.dropped = True
        return bool(closed and d <= self.tol and not self.dropped)

    def scores(self):
        return (0.0 if self.dropped else max(0.0, 1.0 - self._dist() / 0.4)), float(self.best_dist < 0.1)

    # ------------------------------------------------------------------ snapshot interface
    def _payload(self) -> Dict[str, Any]:
        return {
            "t": self.t,
            "state": self.state.tolist(),
            "dropped": self.dropped,
            "best": self.best_dist,
            "timestep": self.timestep,
        }

    def state_hash(self) -> str:
        h = hashlib.sha256(json.dumps(self._payload(), sort_keys=True).encode())
        h.update(repr(self.rng.get_state()[1][:8].tolist() + [self.rng.get_state()[2]]).encode())
        return h.hexdigest()[:24]

    def model_signature(self) -> str:
        return "synthetic-v1"

    def capture_snapshot(self, **meta) -> SimSnapshot:
        return SimSnapshot(
            mj_state=np.asarray(self.state, dtype=np.float64),
            mj_spec=-1,
            timestep=self.timestep,
            reset_next_step=False,
            task_state=copy.deepcopy(self._payload()),
            py_random=None,
            np_random=None,
            env_random=self.rng.get_state(),
            model_signature=self.model_signature(),
            state_hash=self.state_hash(),
            meta=dict(meta),
        )

    def restore_snapshot(self, snap: SimSnapshot) -> str:
        p = copy.deepcopy(snap.task_state)
        self.t, self.state, self.dropped = p["t"], np.asarray(p["state"], dtype=np.float64), p["dropped"]
        self.best_dist, self.timestep = p["best"], p["timestep"]
        self.rng.set_state(snap.env_random)
        got = self.state_hash()
        if got != snap.state_hash:
            raise RestoreError(f"synthetic restore hash {got} != {snap.state_hash}")
        return got

    def offline_strata(self, policy_state: Sequence[float]) -> Dict[str, Any]:
        s = {
            "gripper_open_cmd_state": bool(policy_state[6] >= 0.1),
            "progress": round(self.scores()[0], 4),
            "target_grasped_ever": False,
            "target_grasped_now": False,
            "ee_target_dist": round(self._dist(), 4),
        }
        s["phase"] = phase_label(s)
        return s

    def close(self):
        pass


class SyntheticOatuClient:
    """Seeded fake ``oatu`` server: N chunks toward GOAL with per-sample speed noise; some close the gripper early."""

    def __init__(self, n: int = 20, horizon: int = 10):
        self.n, self.h = n, horizon

    def get_server_metadata(self):
        return {"mode": "oatu", "action_horizon": self.h, "n_samples": self.n, "num_flow_steps": 10}

    def infer(self, req):
        seed = int(req["oatu/seed"])
        rng = np.random.default_rng(seed)
        s = np.asarray(req["observation/state"], dtype=np.float64)
        speed = np.clip(rng.normal(0.02, 0.012, self.n), 0.002, None)
        early = rng.random(self.n) < 0.25
        out = np.tile(s, (self.n, self.h, 1))
        for j in range(self.n):
            p = s[:3].copy()
            for k in range(self.h):
                d = GOAL - p
                p = p + d * min(1.0, speed[j] / max(np.linalg.norm(d), 1e-9)) + rng.normal(0, 0.002, 3)
                out[j, k, :3] = p
                near = np.linalg.norm(GOAL - p) < 0.02
                out[j, k, 6] = 0.0 if (near or (early[j] and k >= 5)) else 1.0
        noise = rng.normal(size=(self.n, self.h, 32)).astype(np.float32)
        norm = np.zeros((self.n, self.h, 32), np.float32)
        norm[..., :7] = out - s
        rep = {
            "actions": out,
            "normalized_action": norm,
            "policy_timing": {"infer_ms": 0.1},
            "oatu/seed_used": seed,
            "oatu/noise": noise,
        }
        if "oatu/capture_tau" in req:
            tau = float(req["oatu/capture_tau"])
            x = (1 - tau) * noise + tau * norm  # exact linear-interpolant toy (not a model)
            v = norm - noise
            rep.update(
                {
                    "oatu/x_tau": x,
                    "oatu/v_tau": v,
                    "oatu/mu_tau": x + (1 - tau) * v,
                    "oatu/capture_t_openpi": 1 - tau,
                    "oatu/capture_step": round(tau * 10),
                    "oatu/capture_tau": tau,
                }
            )
        return rep


def synthetic_track(tasks, episodes: int = 50):
    return {t: [{"seed": i} for i in range(episodes)] for t in tasks}
