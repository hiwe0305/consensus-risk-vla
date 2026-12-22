"""J1 (draft, not registered): jams on LIBERO and branched recovery from the stored state banks.

A *jam* is a window of ``window`` control steps in which the commanded end-effector motion adds up to more than
``cmd_m`` metres while no arm joint moves by more than ``joint_rad``: the controller keeps pushing and the arm does not
follow. The detector is causal: the onset is the step at which the window ends, using only the actions applied before
it and the states up to it, so a robot could act on it online.

State-bank layout (eval_libero.save_state_bank): ``states[t]`` is the flattened MuJoCo state the observation at step t
was rendered from (wait steps included), ``actions[t]`` the action applied at step t, ``qacc_warmstart[t]`` and
``gripper_actions[t]`` the solver warm start and the gripper's accumulated command at that state. ``states[:, 1:8]``
are the seven arm joints. An OSC_POSE action of 1.0 asks for ``STEP_M`` metres in one control step.

No MuJoCo here: ``restore`` drives the LIBERO env passed in and checks that the state was taken; the validity gates
(exact restore, replay of the original actions) run where LIBERO is installed.
"""

from __future__ import annotations

from collections import deque
from typing import Optional

import numpy as np

STEP_M = 0.05  # robosuite OSC_POSE: position output_max (m per control step at action 1.0)
ARM = slice(1, 8)  # arm joint positions inside the flattened state (index 0 is the time)
WINDOW, CMD_M, JOINT_RAD = 40, 0.30, 0.05
HORIZONTAL_SHARE = 0.5  # below this share of horizontal push, the escape only lifts


class RestoreError(RuntimeError):
    pass


def jam_onset(
    states: np.ndarray,
    actions: np.ndarray,
    window: int = WINDOW,
    cmd_m: float = CMD_M,
    joint_rad: float = JOINT_RAD,
    start: int = 0,
) -> int:
    """First step e >= start + window at which [e - window, e) is a jam; -1 if none."""
    states, actions = np.asarray(states, float), np.asarray(actions, float)
    cmd = STEP_M * np.linalg.norm(actions[:, :3], axis=1)
    csum = np.r_[0.0, np.cumsum(cmd)]
    q = states[:, ARM]
    for e in range(start + window, len(actions) + 1):
        if csum[e] - csum[e - window] > cmd_m and np.ptp(q[e - window : e + 1], axis=0).max() < joint_rad:
            return e
    return -1


class JamDetector:
    """Online form of ``jam_onset``: push the applied action and the state it led to; True when a jam ends here."""

    def __init__(self, window: int = WINDOW, cmd_m: float = CMD_M, joint_rad: float = JOINT_RAD):
        self.window, self.cmd_m, self.joint_rad = window, cmd_m, joint_rad
        self.reset(None)

    def reset(self, state) -> None:
        self._cmd = deque(maxlen=self.window)
        self._q = deque(maxlen=self.window + 1)
        if state is not None:
            self._q.append(np.asarray(state, float)[ARM])

    def push(self, action, next_state) -> bool:
        self._cmd.append(STEP_M * float(np.linalg.norm(np.asarray(action, float)[:3])))
        self._q.append(np.asarray(next_state, float)[ARM])
        if len(self._cmd) < self.window:
            return False
        return sum(self._cmd) > self.cmd_m and float(np.ptp(np.array(self._q), axis=0).max()) < self.joint_rad


def escape_actions(
    recent_actions: np.ndarray,
    n_lift: int,
    n_back: int,
    speed: float,
    mode: str = "escape",
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Scripted actions after a jam, gripper command held at its last value.

    escape: n_lift steps straight up, then n_back steps horizontally against the mean commanded horizontal direction
            of ``recent_actions`` (the push into the obstacle); every step has norm ``speed``. When the push is mostly
            downward (horizontal part below HORIZONTAL_SHARE of the mean commanded motion, the common case on LIBERO),
            there is no horizontal direction to retreat along and all n_lift + n_back steps go straight up.
    random: the control for "any perturbation": the same number of steps and the same per-step norm, in one random
            horizontal direction, no lift.
    """
    recent = np.asarray(recent_actions, float)
    grip = float(recent[-1, 6])
    plan = np.zeros((n_lift + n_back, 7))
    plan[:, 6] = grip
    if mode == "escape":
        mean = recent[:, :3].mean(axis=0)
        horiz = mean[:2]
        plan[:n_lift, 2] = speed
        if np.linalg.norm(horiz) >= HORIZONTAL_SHARE * np.linalg.norm(mean) and np.linalg.norm(horiz) > 1e-9:
            plan[n_lift:, :2] = -speed * horiz / np.linalg.norm(horiz)
        else:
            plan[n_lift:, 2] = speed
    elif mode == "random":
        if rng is None:
            raise ValueError("mode='random' needs rng")
        a = rng.uniform(0.0, 2.0 * np.pi)
        plan[:, :2] = speed * np.array([np.cos(a), np.sin(a)])
    elif mode == "antipush":  # J1b arm b: against the mean 3D commanded push (FeCS-G2a: what guidance reduces to)
        mean = recent[:, :3].mean(axis=0)
        if np.linalg.norm(mean) < 1e-9:
            raise ValueError("no push to go against")
        plan[:, :3] = -speed * mean / np.linalg.norm(mean)
    elif mode == "random3d":  # J1b arm b2: same size, one uniform direction of the upper hemisphere
        if rng is None:
            raise ValueError("mode='random3d' needs rng")
        v = rng.normal(size=3)
        v[2] = abs(v[2])
        plan[:, :3] = speed * v / np.linalg.norm(v)
    else:
        raise ValueError(f"unknown mode {mode!r}")
    return plan


def rewind_target(path: np.ndarray, back_m: float) -> np.ndarray:
    """J1b arm r: the point ``back_m`` metres back along the realized end-effector path (last row = now); the path's
    start if it is shorter. The arm came along this path, so it was free when the arm passed."""
    p = np.asarray(path, float)
    left = float(back_m)
    for j in range(len(p) - 1, 0, -1):
        seg = p[j - 1] - p[j]
        n = float(np.linalg.norm(seg))
        if n >= left and n > 0:
            return p[j] + seg * (left / n)
        left -= n
    return p[0].copy()


def rewind_action(pos: np.ndarray, target: np.ndarray, speed: float, grip: float) -> np.ndarray:
    """One OSC step toward ``target``: the position error in command units (STEP_M per unit), its norm capped at
    ``speed``; no rotation; gripper command held."""
    a = np.zeros(7)
    v = (np.asarray(target, float) - np.asarray(pos, float)) / STEP_M
    n = float(np.linalg.norm(v))
    a[:3] = v if n <= speed else v * (speed / n)
    a[6] = grip
    return a


def fixture_poses(env, n_resets: int, seed: int = 7):
    """(body_pos, body_quat) of the model after each of the first n_resets resets following env.seed(seed).

    LIBERO samples the placement of fixtures (bodies without a free joint, e.g. the cabinet) at every reset and writes it
    into model.body_pos / body_quat, which no stored sim state contains. The sample depends on the seed and on the env's
    own history of resets (the conditional sampler reads the current sim), so env must be fresh, as eval_libero's env of
    a task was: seeded once, then reset once per trial, so trial k ran with entry k (J1 pilot: bit-exact replays)."""
    env.seed(seed)
    poses = []
    for _ in range(n_resets):
        env.reset()
        poses.append((np.array(env.sim.model.body_pos, copy=True), np.array(env.sim.model.body_quat, copy=True)))
    return poses


def restore(env, state, qacc_warmstart, gripper_action, timestep: int, tol: float = 1e-9, fixtures=None):
    """Put a LIBERO env (after env.reset()) into a stored state and return the observation rendered from it.

    fixtures (an entry of fixture_poses) go into the model first. set_init_state runs mj_forward, which overwrites the
    solver warm start, so the warm start is written afterwards; the gripper's accumulated command and the env's step
    counter are restored too. Raises RestoreError if the simulator does not hold the state afterwards.

    Exact only at the start of a trial (states[0]): mid-episode the OSC controller's cached pose and orientation goal
    and the fixture-dependent contacts are not in the state. J1 therefore restores states[0] and replays the episode."""
    if fixtures is not None:
        env.sim.model.body_pos[:] = fixtures[0]
        env.sim.model.body_quat[:] = fixtures[1]
    state = np.asarray(state, float)
    obs = env.set_init_state(state)
    got = np.asarray(env.get_sim_state(), float)
    if got.shape != state.shape or np.max(np.abs(got - state)) > tol:
        raise RestoreError("simulator state after restore differs from the stored state")
    env.sim.data.qacc_warmstart[:] = np.asarray(qacc_warmstart, float)
    env.robots[0].gripper.current_action = np.asarray(gripper_action, float).copy()
    getattr(env, "env", env).timestep = int(timestep)
    return obs
