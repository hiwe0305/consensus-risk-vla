#!/usr/bin/env python3
"""OATU E1 step 2: counterfactual candidate branching from stored snapshots (doc Algorithm 4).

For a selected decision with snapshot S, candidates C and repeats r = 0..R-1, every branch (j, r) is

  restore S (hash verified) -> observe (as the source run did at this decision; keeps the Python RNG stream aligned)
  -> execute the first h actions of candidate j -> frozen medoid_h8 continuation until success or the decision's
  common evaluation step T = max_episode_steps (absolute). The k-th continuation decision uses policy seed
  continuation_seed(policy_seed, decision, r, k): independent of j (common random numbers) and of execution order.

Sources of randomness across repeats: the continuation policy's sampling noise (seeded) and EGL render noise (not
controllable, see below). headroom.py reports how often outcomes vary across repeats (doc 8.3).

EGL rendering is not bit-reproducible (measured 2026-11-23: ~5% of renders of an identical state differ in ~2 pixels
by 1 intensity level), and the policy + medoid can amplify one such pixel into a different trajectory. Physics restore
and the seeded server are bit-exact. The checks therefore compare observation traces (compare_traces) instead of
final outcomes: a run that should equal another one is accepted if it is identical, or if the first difference is an
image difference at identical physics and prompt ("render_noise"). Any other first difference fails the gate.

Checks written next to the outcomes (doc tests 9.4.1, 9.4.2, 9.4.4):
  replay_checks_trace.jsonl     --replay-source: branch(medoid, source seeds) vs the source episode's trace
  invariance_checks_trace.jsonl --recheck K: K recorded branches per episode re-run after the others
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional

import numpy as np

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT / "flowbased_aac") not in sys.path:
    sys.path.insert(0, str(_ROOT / "flowbased_aac"))

from flowbased_aac.oatu import PROTOCOL_ID  # noqa: E402
from flowbased_aac.oatu.collect import POLICY_CAMERAS, connect, env_setup, policy_request  # noqa: E402
from flowbased_aac.oatu.policy import ServerError, medoid_select  # noqa: E402
from flowbased_aac.oatu.seeding import continuation_seed, deterministic_seed, source_seed  # noqa: E402
from flowbased_aac.oatu.simulator_branch import SimSnapshot  # noqa: E402
from flowbased_aac.oatu.records import BranchOutcome, CandidateRecord, DecisionRecord, RecordStore  # noqa: E402

CONTINUATION_POLICY_ID = "frozen_medoid_h8_seeded"


def _digest(x) -> str:
    return hashlib.md5(np.ascontiguousarray(x).tobytes()).hexdigest()[:12]


def _observe(env, trace: list, kind: str):
    """Observation for the policy + one trace entry [kind, physics hash, image hash, prompt, reply hash (filled later)].

    The image hash covers the three policy views (cameras 0, 2, 3) as uint8, the same array collect.py stores in
    observations/<key>.npz, so a branch trace is comparable with the source episode."""

    req, rgb, instruction = policy_request(env, False)
    trace.append([kind, env.state_hash(), _digest(rgb[list(POLICY_CAMERAS)]), str(instruction), None])
    return req


def run_branch(
    env,
    sampler,
    snap: SimSnapshot,
    dec: DecisionRecord,
    chunk: np.ndarray,
    seed_fn,
    *,
    candidate_index: int,
    repeat: int,
    h: int,
    T: int,
) -> BranchOutcome:
    """One branch. ``seed_fn(k)`` gives the policy seed of the k-th continuation decision.

    ``obs_trace`` records every observation: "D" = decision-time observation (the source run observed here; same RNG
    consumption, not used for an action), "C" = continuation decision with the hash of the server reply, "P" = the
    post-candidate observation when the episode already ended (only for post_h_state)."""

    t0 = time.time()
    restore_hash = env.restore_snapshot(snap)
    step, success, executed, k, post = int(dec.decision_step), False, 0, 0, None
    trace: list = []
    try:
        _observe(env, trace, "D")
        for action in chunk[:h]:
            success = env.step(action)
            step += 1
            executed += 1
            if success or step >= T:
                break
        # "P": post-candidate observation of an episode that already ended (the source run does not observe there)
        req = _observe(env, trace, "C" if (step < T and not success) else "P")
        post = [round(float(x), 6) for x in req["observation/state"]]
        while step < T and not success:
            rep = sampler.sample(req, seed_fn(k), None)
            trace[-1][4] = _digest(rep.normalized)
            j_med, _ = medoid_select(rep.samples, h)
            for action in rep.samples[j_med][:h]:
                success = env.step(action)
                step += 1
                if success or step >= T:
                    break
            k += 1
            if step < T and not success:
                req = _observe(env, trace, "C")
        progress, intention = env.scores()
        return BranchOutcome(
            decision_id=dec.decision_id,
            candidate_index=candidate_index,
            continuation_seed=repeat,
            protocol_id=PROTOCOL_ID,
            snapshot_restore_hash=restore_hash,
            executed_h=executed,
            evaluation_horizon_T=T,
            continuation_policy_id=CONTINUATION_POLICY_ID,
            terminal_success=bool(success),
            task_progress=round(float(progress), 4),
            intention_score=round(float(intention), 4),
            end_step=step,
            n_continuation_decisions=k,
            post_h_state=post,
            final_state_hash=env.state_hash(),
            branch_valid=True,
            error_reason=None,
            wall_s=round(time.time() - t0, 2),
            obs_trace=trace,
        )
    except ServerError:
        raise
    except (
        Exception
    ) as exc:  # simulator instability / IK failure inside the branch: invalid, logged, not dropped silently
        return BranchOutcome(
            decision_id=dec.decision_id,
            candidate_index=candidate_index,
            continuation_seed=repeat,
            protocol_id=PROTOCOL_ID,
            snapshot_restore_hash=restore_hash,
            executed_h=executed,
            evaluation_horizon_T=T,
            continuation_policy_id=CONTINUATION_POLICY_ID,
            terminal_success=None,
            task_progress=None,
            intention_score=None,
            end_step=step,
            n_continuation_decisions=k,
            post_h_state=post,
            final_state_hash=None,
            branch_valid=False,
            error_reason=f"{type(exc).__name__}: {exc}"[:300],
            wall_s=round(time.time() - t0, 2),
            obs_trace=trace,
        )


def compare_traces(a: list, b: list, final_a: Optional[str] = None, final_b: Optional[str] = None) -> Dict[str, object]:
    """Classify two runs that should be identical (doc 9.4, adapted to non-bit-exact EGL rendering).

    Walk the observations in order; at the first entry where anything differs:
      physics differs                    -> "unexplained_physics" (restore/determinism bug: physics diverged while
                                            every earlier observation and reply was identical)
      prompt differs, physics equal      -> "unexplained_prompt" (Python RNG not restored)
      image differs, physics equal       -> "render_noise" (EGL rasterization; accepted, divergence explained)
      reply differs, image + phys equal  -> "unexplained_server" (non-deterministic policy server)
    No difference and same length/final state -> "identical". Entries of kind "P" (observation after the episode
    ended) are not compared."""

    a = [x for x in a if x[0] != "P"]
    b = [x for x in b if x[0] != "P"]
    for i, (x, y) in enumerate(zip(a, b)):
        if x[1] != y[1]:
            return {"verdict": "unexplained_physics", "index": i}
        if x[3] != y[3]:
            return {"verdict": "unexplained_prompt", "index": i}
        if x[2] != y[2]:
            return {"verdict": "render_noise", "index": i}
        if x[4] is not None and y[4] is not None and x[4] != y[4]:
            return {"verdict": "unexplained_server", "index": i}
    if len(a) != len(b) or (final_a is not None and final_b is not None and final_a != final_b):
        return {"verdict": "unexplained_end", "index": min(len(a), len(b))}
    return {"verdict": "identical", "index": None}


ACCEPTED = ("identical", "render_noise")


def source_trace(cdir: Path, episode_decs: List[DecisionRecord], from_index: int) -> list:
    """Trace of the source episode from decision ``from_index`` on, in the format of run_branch's trace.

    Entry for decision d: physics = the decision's snapshot hash (taken just before its observation; observing does not
    change physics), image hash and prompt from observations/<key>.npz, reply = hash of the stored raw network output
    (the decision-time entry "D" has no reply: the branch executes the stored candidate there)."""

    out = []
    for d in sorted(episode_decs, key=lambda x: x.decision_index):
        if d.decision_index < from_index:
            continue
        if not d.observation_ref:
            raise RuntimeError("replay check needs collect --save-observations")
        o = np.load(cdir / d.observation_ref)
        reply = None
        if d.decision_index > from_index:
            reply = _digest(np.load(cdir / f"candidates/{Path(d.simulator_snapshot_ref).stem}.npz")["action_raw"])
        out.append(
            [
                "D" if d.decision_index == from_index else "C",
                d.snapshot_hash,
                _digest(o["rgb"]),
                str(o["instruction"]),
                reply,
            ]
        )
    return out


def _pick_in_episode(pool: List[DecisionRecord], m: int, seed: int, ekey: str) -> List[DecisionRecord]:
    """M decisions of one episode: one per phase first (fixed phase order, deterministic pick), then evenly spaced."""

    chosen: List[DecisionRecord] = []
    for phase in ("pre_contact", "grasp_or_transfer", "approach", "completing"):
        cands = [d for d in pool if d.strata.get("phase") == phase and d not in chosen]
        if cands and len(chosen) < m:
            chosen.append(cands[deterministic_seed(seed, "pick", ekey, phase) % len(cands)])
    rest = [d for d in pool if d not in chosen]
    while len(chosen) < m and rest:  # evenly spaced fill
        d = (
            rest[len(rest) // 2]
            if not chosen
            else max(rest, key=lambda x: min(abs(x.decision_index - c.decision_index) for c in chosen))
        )
        chosen.append(d)
        rest.remove(d)
    return sorted(chosen, key=lambda d: d.decision_index)


def select_decisions(
    decs: List[DecisionRecord], spec: str, seed: int, episodes: Optional[Dict[str, dict]] = None
) -> List[DecisionRecord]:
    """``all`` | ``stride:K`` (every K-th decision of each episode, from 0) | ``per_episode:M`` (M decisions per episode,
    one per phase first in a fixed phase order, then evenly spaced; deterministic) | ``ids:<file>`` |
    ``stratified:E:M`` (per task: E source episodes balanced between successful and failed ones -- successes first
    up to ceil(E/2), then failures, the other group fills a shortfall; deterministic order -- then M decisions per
    episode as in per_episode; source episodes that ended with a simulator error are skipped)."""

    by_ep: Dict[str, List[DecisionRecord]] = defaultdict(list)
    for d in decs:
        by_ep[d.source_episode_id].append(d)
    for v in by_ep.values():
        v.sort(key=lambda d: d.decision_index)
    if spec == "all":
        return [d for e in sorted(by_ep) for d in by_ep[e]]
    kind, _, val = spec.partition(":")
    if kind == "stride":
        k = int(val)
        return [d for e in sorted(by_ep) for d in by_ep[e] if d.decision_index % k == 0]
    if kind == "ids":
        want = [l.strip() for l in Path(val).read_text().splitlines() if l.strip()]
        idx = {d.decision_id: d for d in decs}
        missing = [w for w in want if w not in idx]
        if missing:
            raise KeyError(f"unknown decision ids: {missing[:5]}")
        return [idx[w] for w in want]
    if kind == "per_episode":
        return [d for e in sorted(by_ep) for d in _pick_in_episode(by_ep[e], int(val), seed, e)]
    if kind == "stratified":
        if episodes is None:
            raise ValueError("stratified selection needs the source episode outcomes")
        e_per_task, m = (int(x) for x in val.split(":"))
        by_task: Dict[str, List[str]] = defaultdict(list)
        for e in by_ep:
            if not episodes[e].get("error"):
                by_task[episodes[e]["task"]].append(e)
        out = []
        for task in sorted(by_task):
            order = sorted(by_task[task], key=lambda e: (deterministic_seed(seed, "episode_order", e), e))
            succ = [e for e in order if episodes[e]["success"]]
            fail = [e for e in order if not episodes[e]["success"]]
            half = (e_per_task + 1) // 2
            chosen = succ[:half] + fail[: e_per_task - min(half, len(succ))]
            chosen += succ[half:][: max(0, e_per_task - len(chosen))]  # successes fill a shortage of failures
            for e in sorted(chosen):
                out.extend(_pick_in_episode(by_ep[e], m, seed, e))
        return out
    raise ValueError(f"unknown --decisions spec {spec!r}")


CANDIDATE_SUBSET_SEED = 20261127


def candidate_set(decision: DecisionRecord, cands: List[CandidateRecord], spec: str) -> List[int]:
    if spec == "all":
        return list(range(decision.N))
    if spec == "medoid":  # medoid only (cheap paired baseline for a selector A/B)
        return [decision.medoid_index]
    if spec.startswith("random:"):  # medoid + K others, fixed per decision (critic training data)
        others = [j for j in range(decision.N) if j != decision.medoid_index]
        rng = np.random.default_rng(deterministic_seed(CANDIDATE_SUBSET_SEED, "candidate_subset", decision.decision_id))
        k = min(int(spec.split(":", 1)[1]), len(others))
        return sorted([decision.medoid_index] + [int(x) for x in rng.choice(others, k, replace=False)])
    if spec == "smoke":
        return sorted(c.candidate_index for c in cands if c.roles)
    return sorted({int(x) for x in spec.split(",")} | {decision.medoid_index})


def run(args) -> Dict[str, object]:
    cdir = Path(args.collect_dir).resolve()
    out = Path(args.out).resolve() if args.out else cdir / f"branches_{args.tag}"
    out.mkdir(parents=True, exist_ok=True)
    cargs = json.loads((cdir / "args.json").read_text())
    synthetic = bool(cargs.get("synthetic"))
    track, _, track_cfg, env_factory, _, open_env = env_setup(cargs["track"], cargs["tasks"], synthetic)
    sampler = connect(args.port, args.host, synthetic)
    payload = {k: v for k, v in vars(args).items() if k not in ("host", "port", "out")}
    payload.update(collect_dir=str(cdir), protocol_id=PROTOCOL_ID, continuation_policy_id=CONTINUATION_POLICY_ID)
    if (out / "args.json").exists():
        prev = json.loads((out / "args.json").read_text())
        diff = [k for k in ("decisions", "candidates", "repeats", "policy_seed") if prev.get(k) != payload.get(k)]
        if diff:
            raise ValueError(f"{out} has different settings {diff}")
    (out / "args.json").write_text(json.dumps(payload, indent=2) + "\n")

    decs = RecordStore(cdir / "decisions.jsonl", DecisionRecord).read()
    cand_by_dec: Dict[str, List[CandidateRecord]] = defaultdict(list)
    for c in RecordStore(cdir / "candidates.jsonl", CandidateRecord).read():
        cand_by_dec[c.decision_id].append(c)
    episodes = {}
    if (cdir / "episodes.jsonl").exists():
        for l in (cdir / "episodes.jsonl").read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                episodes[r["source_episode_id"]] = r
    decs = [d for d in decs if d.source_episode_id in episodes]  # only finished source episodes
    selected = select_decisions(decs, args.decisions, args.policy_seed, episodes)
    if args.max_decisions:
        selected = selected[: args.max_decisions]
    if args.shard:  # split by source episode: worker k of W takes episodes k, k+W, ... (sorted order)
        k, w = (int(x) for x in args.shard.split("/"))
        eps_sorted = sorted({d.source_episode_id for d in selected})
        mine = set(eps_sorted[k::w])
        selected = [d for d in selected if d.source_episode_id in mine]
    outcomes = RecordStore(out / "outcomes.jsonl", BranchOutcome)
    done_elsewhere = set()
    for other in args.skip_done_in or []:  # e.g. the main dir when shard workers finish an interrupted track
        done_elsewhere |= {o.key for o in RecordStore(Path(other) / "outcomes.jsonl", BranchOutcome).read()}
    repeats = list(range(args.repeats))
    by_ep: Dict[str, List[DecisionRecord]] = defaultdict(list)
    for d in selected:
        by_ep[d.source_episode_id].append(d)
    n_new = 0
    verdicts = {"replay": Counter(), "invariance": Counter()}
    ep_decs: Dict[str, List[DecisionRecord]] = defaultdict(list)
    for d in decs:
        ep_decs[d.source_episode_id].append(d)

    for ekey, eds in by_ep.items():
        src = episodes[ekey]
        env = open_env(env_factory, src["task"], track_cfg[src["task"]][src["episode"]], src["seed"])
        recorded: List[tuple] = []
        if env.model_signature() != eds[0].model_signature:
            # VLABench rebuilt a different scene for this episode config (observed on some T6 episodes; the scene
            # build draws from random / os.listdir). Never branch from a wrong scene: skip, record, continue.
            with open(out / "skipped_episodes.jsonl", "a") as handle:
                handle.write(
                    json.dumps(
                        {
                            "source_episode_id": ekey,
                            "reason": "scene_not_reproducible",
                            "stored_signature": eds[0].model_signature,
                            "rebuilt_signature": env.model_signature(),
                            "decisions": [d.decision_id for d in eds],
                        }
                    )
                    + "\n"
                )
            print(f"[oatu branch] SKIP {ekey}: rebuilt scene differs from the collected one", flush=True)
            env.close()
            continue
        try:
            for dec in eds:
                snap = SimSnapshot.load(cdir / dec.simulator_snapshot_ref)
                if snap.state_hash != dec.snapshot_hash:
                    raise RuntimeError(f"{dec.decision_id}: snapshot file hash differs from the decision record")
                arrays = np.load(cdir / cand_by_dec[dec.decision_id][0].arrays_ref)
                samples = arrays["action_exec"]
                T = int(dec.max_episode_steps)
                cset = candidate_set(dec, cand_by_dec[dec.decision_id], args.candidates)
                if dec.medoid_index not in cset:
                    raise RuntimeError(f"{dec.decision_id}: medoid not in the candidate set")
                for r in repeats:
                    order = list(cset)
                    if args.shuffle_order:
                        rng = np.random.default_rng(deterministic_seed(args.policy_seed, "order", dec.decision_id, r))
                        order = [int(x) for x in rng.permutation(order)]
                    for j in order:
                        key = (dec.decision_id, j, r, PROTOCOL_ID)
                        recorded.append((dec, snap, samples, j, r, T))
                        if key in outcomes or key in done_elsewhere or args.checks_only:
                            continue
                        seed_fn = lambda k, _d=dec, _r=r: continuation_seed(args.policy_seed, _d.decision_id, _r, k)
                        res = run_branch(
                            env, sampler, snap, dec, samples[j], seed_fn, candidate_index=j, repeat=r, h=dec.h, T=T
                        )
                        outcomes.append(res)
                        n_new += 1
                        print(
                            f"[oatu branch] {dec.decision_id} j={j} r={r} success={res.terminal_success} "
                            f"end={res.end_step}/{T} valid={res.branch_valid} {res.wall_s}s",
                            flush=True,
                        )
                if args.replay_source:  # source seeds + medoid must retrace the source episode (up to render noise)
                    seed_fn = lambda k, _d=dec: source_seed(cargs["policy_seed"], ekey, _d.decision_index + 1 + k)
                    res = run_branch(
                        env,
                        sampler,
                        snap,
                        dec,
                        samples[dec.medoid_index],
                        seed_fn,
                        candidate_index=dec.medoid_index,
                        repeat=-1,
                        h=dec.h,
                        T=T,
                    )
                    ref = source_trace(cdir, ep_decs[ekey], dec.decision_index)
                    cmp = compare_traces(res.obs_trace or [], ref, res.final_state_hash, src["final_state_hash"])
                    if not res.branch_valid:
                        cmp = {"verdict": "invalid_branch", "index": None}
                    verdicts["replay"][cmp["verdict"]] += 1
                    with open(out / "replay_checks_trace.jsonl", "a") as handle:
                        handle.write(
                            json.dumps(
                                {
                                    "decision_id": dec.decision_id,
                                    **cmp,
                                    "accepted": cmp["verdict"] in ACCEPTED,
                                    "branch": [res.terminal_success, res.end_step, res.final_state_hash],
                                    "source": [src["success"], src["end_step"], src["final_state_hash"]],
                                    "n_obs": [len(res.obs_trace or []), len(ref)],
                                    "error": res.error_reason,
                                }
                            )
                            + "\n"
                        )
                    print(f"[oatu replay] {dec.decision_id} {cmp}", flush=True)
            if args.recheck and recorded:  # branch-order invariance: re-run some branches after the others
                stored = {o.key: o for o in outcomes.read()}
                pick = np.random.default_rng(deterministic_seed(args.policy_seed, "recheck", ekey)).permutation(
                    len(recorded)
                )[: args.recheck]
                for i in sorted(pick, reverse=True):
                    dec, snap, samples, j, r, T = recorded[i]
                    seed_fn = lambda k, _d=dec, _r=r: continuation_seed(args.policy_seed, _d.decision_id, _r, k)
                    run = lambda: run_branch(
                        env, sampler, snap, dec, samples[j], seed_fn, candidate_index=j, repeat=r, h=dec.h, T=T
                    )
                    old = stored.get((dec.decision_id, j, r, PROTOCOL_ID))
                    if old is None or old.obs_trace is None:  # no trace stored: run twice with another branch between
                        old = run()
                        other = [x for x in recorded if x[0] is dec and x[3] != j] or [
                            recorded[(i + 1) % len(recorded)]
                        ]
                        d2, s2, a2, j2, r2, T2 = other[0]
                        run_branch(
                            env,
                            sampler,
                            s2,
                            d2,
                            a2[j2],
                            lambda k: continuation_seed(args.policy_seed, d2.decision_id, r2, k),
                            candidate_index=j2,
                            repeat=r2,
                            h=d2.h,
                            T=T2,
                        )
                    res = run()
                    cmp = compare_traces(
                        old.obs_trace or [], res.obs_trace or [], old.final_state_hash, res.final_state_hash
                    )
                    verdicts["invariance"][cmp["verdict"]] += 1
                    with open(out / "invariance_checks_trace.jsonl", "a") as handle:
                        handle.write(
                            json.dumps(
                                {
                                    "decision_id": dec.decision_id,
                                    "candidate_index": j,
                                    "repeat": r,
                                    **cmp,
                                    "accepted": cmp["verdict"] in ACCEPTED,
                                    "first": [old.terminal_success, old.end_step, old.final_state_hash],
                                    "again": [res.terminal_success, res.end_step, res.final_state_hash],
                                }
                            )
                            + "\n"
                        )
                    print(f"[oatu recheck] {dec.decision_id} j={j} r={r} {cmp}", flush=True)
        finally:
            env.close()
    unexplained = {k: sum(n for v, n in c.items() if v not in ACCEPTED) for k, c in verdicts.items()}
    return {
        "out": str(out),
        "selected_decisions": len(selected),
        "new_branches": n_new,
        "replay_verdicts": dict(verdicts["replay"]),
        "invariance_verdicts": dict(verdicts["invariance"]),
        "replay_unexplained": unexplained["replay"],
        "invariance_unexplained": unexplained["invariance"],
    }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--collect-dir", required=True)
    ap.add_argument("--out", default=None, help="default: <collect-dir>/branches_<tag>")
    ap.add_argument("--tag", default="smoke")
    ap.add_argument(
        "--decisions", default="per_episode:3", help="all | stride:K | per_episode:M | stratified:E:M | ids:<file>"
    )
    ap.add_argument("--max-decisions", type=int, default=None)
    ap.add_argument(
        "--candidates",
        default="smoke",
        help="smoke (role subset, 4-6) | all (N) | medoid | random:K (medoid + K others) | comma list (+medoid)",
    )
    ap.add_argument("--repeats", type=int, default=3, help="continuation repeats r = 0..R-1 (doc: pilot 3)")
    ap.add_argument("--policy-seed", type=int, default=20261122)
    ap.add_argument(
        "--shuffle-order",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="randomize candidate order per (decision, repeat); results must not depend on it",
    )
    ap.add_argument("--replay-source", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--recheck", type=int, default=2, help="branches re-run per episode for the invariance check")
    ap.add_argument("--shard", default=None, help="K/W: this worker takes source episodes K, K+W, ...")
    ap.add_argument(
        "--skip-done-in",
        nargs="*",
        default=None,
        help="other branch dirs whose recorded (decision, candidate, repeat) keys are skipped here",
    )
    ap.add_argument(
        "--checks-only",
        action="store_true",
        help="run only the replay / invariance checks on the selected decisions (no new outcomes)",
    )
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8730)
    return ap


def main(argv=None) -> int:
    print(json.dumps(run(build_parser().parse_args(argv)), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
