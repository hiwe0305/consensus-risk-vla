#!/usr/bin/env python3
"""OATU E1 step 1: medoid_h8 source rollouts with a full snapshot and all N candidates at every decision.

Run in .venv-vlabench against ``serve.py --mode oatu``. Per episode (same episode configs and env seeding as
eval_vlabench.py, seed = --env-seed + episode):

  decision k:  snapshot (before the observation, so the Python RNG stream of a branch matches) -> observe ->
               N candidates with policy seed source_seed(policy_seed, episode, k) [+ flow capture at tau] ->
               medoid (ccs.select_chunk, unchanged) -> execute h actions.

Outputs (``--out``): args.json, run_info.json, episodes.jsonl (source outcome), decisions.jsonl, candidates.jsonl,
candidates/<key>.npz (actions [N,H,7], raw network output [N,H,32], noise, x_tau / v_tau / mu_tau),
snapshots/<key>.pkl (offline only), observations/<key>.npz (--save-observations: the policy's three RGB views +
state + instruction). Resume = rerun the same command: finished episodes are skipped; decisions of an interrupted
episode are recomputed and must reproduce the stored snapshot hash and medoid (determinism check).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Dict

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
for _p in (ROOT / "flowbased_aac", ROOT / "external" / "openpi" / "packages" / "openpi-client" / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
os.environ.setdefault("VLABENCH_ROOT", str(ROOT / "external" / "VLABench" / "VLABench"))

from flowbased_aac.oatu import PROTOCOL_ID  # noqa: E402
from flowbased_aac.oatu.policy import SeededSampler, ServerError, candidate_roles, medoid_select, mode_ids  # noqa: E402
from flowbased_aac.oatu.seeding import source_seed  # noqa: E402
from flowbased_aac.oatu.records import (
    CandidateRecord,
    DecisionRecord,
    RecordStore,
    episode_key,
    file_key,  # noqa: E402
    make_decision_id,
)

POLICY_CAMERAS = (0, 2, 3)  # right, forward, wrist: the views the policy reads (common.policy_request)
CHECKPOINT_ID = "VLABench/pi05-primitive-10task"
SOURCE_POLICY = "medoid_h8"


def connect(port: int, host: str = "127.0.0.1", synthetic: bool = False) -> SeededSampler:
    if synthetic:
        from flowbased_aac.oatu.synthetic import SyntheticOatuClient

        return SeededSampler(SyntheticOatuClient())
    from openpi_client import websocket_client_policy

    for attempt in range(30):
        try:
            return SeededSampler(websocket_client_policy.WebsocketClientPolicy(host=host, port=port))
        except TimeoutError as exc:
            if attempt == 29:
                raise ServerError(f"handshake failed 30 times: {exc}") from exc
            time.sleep(5)
    raise AssertionError


def env_setup(track_arg: str, tasks_arg: str, synthetic: bool):
    """(track name, task list, track config, env factory, max_steps fn, open_env fn)."""

    from flowbased_aac.vlabench import common

    track = common.resolve_track(track_arg)
    tasks = common.resolve_tasks(tasks_arg, track) if not synthetic else [t.strip() for t in tasks_arg.split(",")]
    if synthetic:
        from flowbased_aac.oatu.synthetic import SyntheticSnapEnv, synthetic_track

        def open_env(factory, task, cfg, seed):
            return factory(task, cfg)

        return track, tasks, synthetic_track(tasks), SyntheticSnapEnv, (lambda task: 60), open_env
    from flowbased_aac.oatu.simulator_branch import make_vlabench_env_class
    from flowbased_aac.vlabench import eval_vlabench as ev

    return track, tasks, ev.load_track(track), make_vlabench_env_class(), ev.max_episode_length, ev.open_env


def software_info(synthetic: bool) -> Dict[str, str]:
    if synthetic:
        return {"synthetic": "1"}
    from flowbased_aac.vlabench.eval_vlabench import software_versions

    return software_versions()


def policy_request(env, synthetic: bool):
    from flowbased_aac.vlabench import common

    rgb, ee_state, instruction = env.observe(cameras=POLICY_CAMERAS)
    return common.policy_request(rgb, ee_state, instruction), rgb, instruction


def parse_ids(text: str):
    from flowbased_aac.vlabench.eval_vlabench import parse_ids as _p

    return _p(text)


def run(args) -> Dict[str, object]:
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    track, tasks, track_cfg, env_factory, max_len, open_env = env_setup(args.track, args.tasks, args.synthetic)
    sampler = connect(args.port, args.host, args.synthetic)
    horizon = int(sampler.metadata.get("action_horizon", 10))
    if not 1 <= args.h <= horizon:
        raise ValueError(f"--h {args.h} outside [1, {horizon}]")

    payload = {k: v for k, v in vars(args).items() if k not in ("host", "port", "out")}
    payload.update(track_resolved=track, tasks_resolved=tasks, protocol_id=PROTOCOL_ID, source_policy=SOURCE_POLICY)
    if (out / "args.json").exists():
        prev = json.loads((out / "args.json").read_text())
        diff = [k for k in payload if prev.get(k) != payload[k] and k != "episode_ids"]
        if diff:
            raise ValueError(f"{out} was collected with different settings {diff}")
    (out / "args.json").write_text(json.dumps(payload, indent=2) + "\n")
    (out / "run_info.json").write_text(
        json.dumps(
            {"server": sampler.metadata, "software": software_info(args.synthetic), "started": time.strftime("%F %T")},
            indent=2,
            default=str,
        )
        + "\n"
    )

    decisions = RecordStore(out / "decisions.jsonl", DecisionRecord)
    candidates = RecordStore(out / "candidates.jsonl", CandidateRecord)
    stored = {d.decision_id: d for d in decisions.read()}
    done = set()
    if (out / "episodes.jsonl").exists():
        done = {
            json.loads(l)["source_episode_id"] for l in (out / "episodes.jsonl").read_text().splitlines() if l.strip()
        }
    env_version = software_info(args.synthetic).get("vlabench_commit", "synthetic" if args.synthetic else "?")
    n_checked = 0

    for task in tasks:
        max_steps = args.max_steps or max_len(task)
        for ep in parse_ids(args.episode_ids):
            ekey = episode_key(track, task, ep)
            if ekey in done:
                continue
            if ep >= len(track_cfg[task]):  # e.g. T2 insert_flower has only 10 episode configs
                print(
                    f"[oatu collect] {track}/{task}: no episode config {ep} (has {len(track_cfg[task])}), skipped",
                    flush=True,
                )
                continue
            seed = args.env_seed + ep
            env = open_env(env_factory, task, track_cfg[task][ep], seed)
            started, step, k, success, error = time.time(), 0, 0, False, ""
            try:
                while step < max_steps and not success:
                    did = make_decision_id(PROTOCOL_ID, track, task, ep, k)
                    fk = file_key(did)
                    snap = env.capture_snapshot(sim_step=step, decision_index=k, decision_id=did)
                    request, rgb, instruction = policy_request(env, args.synthetic)
                    state = np.asarray(request["observation/state"], dtype=np.float64)
                    strata = env.offline_strata(state)
                    pseed = source_seed(args.policy_seed, ekey, k)
                    rep = sampler.sample(request, pseed, args.capture_tau)
                    j_med, D = medoid_select(rep.samples, args.h)

                    if did in stored:  # resumed episode: recompute and require identical results
                        old = stored[did]
                        if old.snapshot_hash != snap.state_hash or old.medoid_index != j_med:
                            raise RuntimeError(
                                f"non-deterministic rerun at {did}: snapshot {old.snapshot_hash} vs "
                                f"{snap.state_hash}, medoid {old.medoid_index} vs {j_med}"
                            )
                        n_checked += 1
                    else:
                        snap.save(out / "snapshots" / f"{fk}.pkl")
                        arrays = {"action_exec": rep.samples.astype(np.float64), "state": state}
                        for name, arr in (
                            ("action_raw", rep.normalized),
                            ("noise", rep.noise),
                            ("x_tau", rep.x_tau),
                            ("v_tau", rep.v_tau),
                            ("mu_tau", rep.mu_tau),
                        ):
                            if arr is not None:
                                arrays[name] = arr
                        (out / "candidates").mkdir(exist_ok=True)
                        np.savez_compressed(out / "candidates" / f"{fk}.npz", **arrays)
                        obs_ref = None
                        if args.save_observations:
                            (out / "observations").mkdir(exist_ok=True)
                            obs_ref = f"observations/{fk}.npz"
                            np.savez_compressed(
                                out / obs_ref,
                                rgb=rgb[list(POLICY_CAMERAS)],
                                cameras=POLICY_CAMERAS,
                                state=state,
                                instruction=instruction,
                            )
                        roles = candidate_roles(rep.samples, args.h, j_med, args.n_random, pseed)
                        modes = mode_ids(rep.samples, args.h, j_med)
                        diag = {
                            "infer_ms": round(rep.infer_ms, 2),
                            **{f"capture_{k2}": v for k2, v in rep.capture.items()},
                        }
                        for j in range(rep.samples.shape[0]):
                            candidates.append(
                                CandidateRecord(
                                    decision_id=did,
                                    candidate_index=j,
                                    initial_flow_noise_seed=pseed,
                                    arrays_ref=f"candidates/{fk}.npz",
                                    medoid_distance=round(float(D[j]), 6),
                                    is_medoid=j == j_med,
                                    roles=tuple(roles.get(j, ())),
                                    mode_id=int(modes[j]),
                                    diagnostics=diag if j == 0 else {},
                                )
                            )
                        decisions.append(
                            DecisionRecord(
                                decision_id=did,
                                source_episode_id=ekey,
                                task_id=task,
                                track_or_suite=track,
                                initial_seed=seed,
                                decision_step=step,
                                decision_index=k,
                                source_policy=SOURCE_POLICY,
                                checkpoint_id=CHECKPOINT_ID,
                                env_version=env_version,
                                controller_type="vlabench_abs_pose_ik" if not args.synthetic else "synthetic",
                                observation_ref=obs_ref,
                                simulator_snapshot_ref=f"snapshots/{fk}.pkl",
                                snapshot_hash=snap.state_hash,
                                model_signature=snap.model_signature,
                                action_space="absolute",
                                H=int(rep.samples.shape[1]),
                                h=args.h,
                                N=int(rep.samples.shape[0]),
                                tau=args.capture_tau,
                                action_normalization_id=f"{CHECKPOINT_ID}/norm_stats",
                                flow_time_convention="noise_to_data",
                                outcome_protocol_id=PROTOCOL_ID,
                                policy_seed=pseed,
                                max_episode_steps=max_steps,
                                medoid_index=j_med,
                                strata=strata,
                            )
                        )
                    for action in rep.samples[j_med][: args.h]:
                        success = env.step(action)
                        step += 1
                        if success or step >= max_steps:
                            break
                    k += 1
                progress, intention = env.scores()
                final_hash = env.state_hash()
            except ServerError:
                raise
            except Exception as exc:  # unstable simulation etc.: recorded, the episode's decisions stay usable
                import traceback

                traceback.print_exc()
                error, progress, intention, final_hash = f"{type(exc).__name__}: {exc}"[:300], None, None, None
            finally:
                env.close()
            rec = {
                "source_episode_id": ekey,
                "track": track,
                "task": task,
                "episode": ep,
                "seed": seed,
                "success": bool(success),
                "progress": progress,
                "intention": intention,
                "end_step": step,
                "max_steps": max_steps,
                "n_decisions": k,
                "final_state_hash": final_hash,
                "error": error,
                "wall_s": round(time.time() - started, 1),
            }
            with open(out / "episodes.jsonl", "a") as handle:
                handle.write(json.dumps(rec) + "\n")
            print(
                f"[oatu collect] {ekey} success={int(success)} steps={step}/{max_steps} decisions={k}"
                f"{' ERROR ' + error if error else ''}",
                flush=True,
            )
    return {"out": str(out), "decisions": len(decisions.read()), "resume_checked": n_checked}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--track", default="T1")
    ap.add_argument("--tasks", default="select_toy", help="comma-separated task names or primitive_10")
    ap.add_argument("--episode-ids", default="0", help="e.g. 0-4 or 3,7")
    ap.add_argument("--env-seed", type=int, default=0, help="python/numpy seed of episode i = env_seed + i (evaluator)")
    ap.add_argument("--policy-seed", type=int, default=20261122, help="base of all policy seeds (doc config)")
    ap.add_argument("--h", type=int, default=8)
    ap.add_argument("--capture-tau", type=float, default=0.5, help="flow capture time (doc convention); <0 disables")
    ap.add_argument("--n-random", type=int, default=1, help="random candidates in the smoke subset roles")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--save-observations", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8730)
    ap.add_argument("--out", required=True)
    ap.add_argument("--synthetic", action="store_true", help="CPU synthetic env + client (pipeline test)")
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.capture_tau is not None and args.capture_tau < 0:
        args.capture_tau = None
    print(json.dumps(run(args), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
