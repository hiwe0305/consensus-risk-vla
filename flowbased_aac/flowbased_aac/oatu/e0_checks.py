#!/usr/bin/env python3
"""OATU E0: reproduction and instrumentation checks (doc section 7 E0, tests 9.2, 9.4, 9.6). Run in .venv-vlabench.

  medoid-parity   recompute the medoid on the 20 samples stored in the old medoid_h8 state banks and compare with the
                  executed pick (ccs.py unchanged; doc 9.6). Samples were stored as float32, so near-ties can flip:
                  mismatches are reported with their consensus gap.
  sim-restore     real VLABench: snapshot/restore hash, straight run == restored run, independence from a branch run
                  in between, restore into a freshly built env from disk, no uncaptured Python task state, restore
                  after a terminal (success) branch. Action sequences: executed actions of an old episode.
  server-parity   needs ``serve.py --mode oatu``: same seed twice -> identical; flow capture ON vs OFF with one seed ->
                  identical actions (within float tolerance); capture time = 1 - tau; N candidates finite.
  compare-collect two collect dirs of the same episodes must be identical (snapshot hashes, medoids, episode outcomes).

Exit code 0 only if every requested check passes ([GATE E0]). Results also go to --report (JSON).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path
import sys
import time
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
for _p in (ROOT / "flowbased_aac", ROOT / "external" / "openpi" / "packages" / "openpi-client" / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
os.environ.setdefault("VLABENCH_ROOT", str(ROOT / "external" / "VLABench" / "VLABench"))


def medoid_parity(pattern: str, h: int = 8) -> Dict[str, object]:
    from flowbased_aac.ccs import VARIANTS, select_chunk
    from flowbased_aac.oatu.policy import medoid_select

    files = sorted(glob.glob(pattern))
    n = mism = wrapper_mism = 0
    gaps: List[float] = []
    examples = []
    for f in files:
        d = np.load(f)
        if "picks" not in d.files or "aac_samples" not in d.files:
            continue
        for i, (s, p) in enumerate(zip(d["aac_samples"], d["picks"])):
            s = s.astype(np.float64)
            res = select_chunk(s, h, None, 0, VARIANTS["medoid"])
            j, _ = medoid_select(s, h)
            n += 1
            wrapper_mism += int(j != res.index)
            if res.index != int(p):
                mism += 1
                D = np.asarray(res.consensus)
                gaps.append(float(D[int(p)] - D[res.index]))
                if len(examples) < 5:
                    examples.append(
                        {
                            "file": Path(f).name,
                            "decision": i,
                            "stored": int(p),
                            "recomputed": res.index,
                            "D_gap_m": round(gaps[-1], 8),
                        }
                    )
    ok = n > 0 and wrapper_mism == 0 and (mism == 0 or max(gaps) < 1e-5)
    return {
        "check": "medoid-parity",
        "ok": bool(ok),
        "files": len(files),
        "decisions": n,
        "mismatches": mism,
        "max_D_gap_m": max(gaps) if gaps else 0.0,
        "wrapper_mismatches": wrapper_mism,
        "examples": examples,
        "note": "stored samples are float32; a mismatch with D gap < 1e-5 m is a float32 near-tie",
    }


def sim_restore(track: str, task: str, episode: int, bank: str, split: int, length: int, scratch: Path):
    from flowbased_aac.oatu.simulator_branch import SimSnapshot, make_vlabench_env_class
    from flowbased_aac.vlabench import common
    from flowbased_aac.vlabench import eval_vlabench as ev

    Env = make_vlabench_env_class()
    cfg = ev.load_track(common.resolve_track(track))
    acts = np.load(bank)["executed_actions"].astype(np.float64)
    if len(acts) < split + 2:
        raise ValueError(f"{bank} has only {len(acts)} actions")
    res: Dict[str, object] = {"check": "sim-restore", "bank": bank, "split": split}

    def run(env, seq):
        done = False
        for a in seq:
            done = env.step(a)
            if done:
                break
        return env.state_hash(), bool(done), tuple(round(x, 6) for x in env.scores()), env.scan_simple_task_attrs()

    env = ev.open_env(Env, task, cfg[task][episode], episode)
    for a in acts[:split]:
        env.step(a)
    snap = env.capture_snapshot(sim_step=split)
    res["restore_hash_ok"] = env.restore_snapshot(snap) == snap.state_hash
    seq = acts[split : split + length]
    straight = run(env, seq)
    env.restore_snapshot(snap)
    again = run(env, seq)
    res["restored_equals_straight"] = again[:3] == straight[:3]
    res["task_attrs_equal"] = again[3] == straight[3]
    env.restore_snapshot(snap)
    run(env, acts[split + length // 2 : split + length])  # an unrelated branch in between
    env.restore_snapshot(snap)
    res["independent_of_previous_branch"] = run(env, seq)[:3] == straight[:3]
    # terminal handling: run the old episode to its end; if it succeeded, restore afterwards must still work
    env.restore_snapshot(snap)
    tail = run(env, acts[split:])
    res["tail_reached_success"] = tail[1]
    env.restore_snapshot(snap)
    res["restore_after_terminal_ok"] = run(env, seq)[:3] == straight[:3]
    path = scratch / "e0_snapshot.pkl"
    snap.save(path)
    env.close()
    env2 = ev.open_env(Env, task, cfg[task][episode], episode)
    loaded = SimSnapshot.load(path)
    env2.restore_snapshot(loaded)
    res["rebuilt_env_equals_straight"] = run(env2, seq)[:3] == straight[:3]
    env2.close()
    res["straight"] = {"hash": straight[0], "success": straight[1], "scores": straight[2]}
    res["ok"] = all(
        res[k]
        for k in (
            "restore_hash_ok",
            "restored_equals_straight",
            "task_attrs_equal",
            "independent_of_previous_branch",
            "restore_after_terminal_ok",
            "rebuilt_env_equals_straight",
        )
    )
    return res


def server_parity(port: int, track: str, task: str, episode: int, taus: List[float], steps: int, atol: float):
    from flowbased_aac.oatu.collect import POLICY_CAMERAS, connect
    from flowbased_aac.oatu.simulator_branch import make_vlabench_env_class
    from flowbased_aac.vlabench import common
    from flowbased_aac.vlabench import eval_vlabench as ev

    sampler = connect(port)
    Env = make_vlabench_env_class()
    cfg = ev.load_track(common.resolve_track(track))
    env = ev.open_env(Env, task, cfg[task][episode], episode)
    res: Dict[str, object] = {"check": "server-parity", "server": sampler.metadata, "states": []}
    ok = True
    try:
        for s in range(3):
            rgb, ee, instr = env.observe(cameras=POLICY_CAMERAS)
            req = common.policy_request(rgb, ee, instr)
            a = sampler.sample(req, 1234 + s, None)
            b = sampler.sample(req, 1234 + s, None)
            st = {
                "same_seed_identical": bool(np.array_equal(a.normalized, b.normalized)),
                "different_seed_differs": bool(
                    not np.array_equal(a.normalized, sampler.sample(req, 999 + s).normalized)
                ),
                "noise_returned": a.noise is not None and a.noise.shape == a.normalized.shape,
            }
            for tau in taus:
                c = sampler.sample(req, 1234 + s, tau)
                dn = float(np.abs(c.normalized - a.normalized).max())
                da = float(np.abs(c.samples - a.samples).max())
                st[f"tau{tau}"] = {
                    "max_abs_diff_normalized": dn,
                    "max_abs_diff_actions": da,
                    "capture_t_openpi": c.capture.get("capture_t_openpi"),
                    "time_ok": abs(c.capture.get("capture_t_openpi", -9) - (1 - tau)) < 1e-4,
                    "noise_equal": bool(np.array_equal(c.noise, a.noise)),
                    "finite": bool(all(np.all(np.isfinite(x)) for x in (c.x_tau, c.v_tau, c.mu_tau))),
                    "medoid_equal": None,
                }
                from flowbased_aac.oatu.policy import medoid_select

                st[f"tau{tau}"]["medoid_equal"] = medoid_select(c.samples, 8)[0] == medoid_select(a.samples, 8)[0]
                st[f"tau{tau}"]["ok"] = (
                    dn <= atol
                    and st[f"tau{tau}"]["time_ok"]
                    and st[f"tau{tau}"]["noise_equal"]
                    and st[f"tau{tau}"]["finite"]
                )
                ok &= st[f"tau{tau}"]["ok"]
            ok &= st["same_seed_identical"] and st["different_seed_differs"] and st["noise_returned"]
            res["states"].append(st)
            from flowbased_aac.oatu.policy import medoid_select

            j, _ = medoid_select(a.samples, 8)
            for act in a.samples[j][:steps]:
                if env.step(act):
                    break
    finally:
        env.close()
    res["atol"] = atol
    res["ok"] = bool(ok)
    return res


def dump_request(track: str, task: str, episode: int, out: Path) -> Dict[str, object]:
    """Save one real policy request (the decision-0 observation) for ``flow_server.py --request`` (in-process check)."""

    from flowbased_aac.oatu.collect import POLICY_CAMERAS
    from flowbased_aac.oatu.simulator_branch import make_vlabench_env_class
    from flowbased_aac.vlabench import common
    from flowbased_aac.vlabench import eval_vlabench as ev

    cfg = ev.load_track(common.resolve_track(track))
    env = ev.open_env(make_vlabench_env_class(), task, cfg[task][episode], episode)
    rgb, ee, instr = env.observe(cameras=POLICY_CAMERAS)
    env.close()
    req = common.policy_request(rgb, ee, instr)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **{k: v for k, v in req.items() if k != "prompt"}, prompt=np.array(req["prompt"]))
    return {"check": "dump-request", "ok": True, "path": str(out), "prompt": req["prompt"]}


def compare_collect(a: Path, b: Path) -> Dict[str, object]:
    from flowbased_aac.oatu.records import DecisionRecord, RecordStore

    da = {d.decision_id: d for d in RecordStore(a / "decisions.jsonl", DecisionRecord).read()}
    db = {d.decision_id: d for d in RecordStore(b / "decisions.jsonl", DecisionRecord).read()}
    common_ids = sorted(set(da) & set(db))
    diff = [
        i for i in common_ids if (da[i].snapshot_hash, da[i].medoid_index) != (db[i].snapshot_hash, db[i].medoid_index)
    ]
    act_diff = 0
    for i in common_ids:
        fa = np.load(a / f"candidates/{Path(da[i].simulator_snapshot_ref).stem}.npz")["action_exec"]
        fb = np.load(b / f"candidates/{Path(db[i].simulator_snapshot_ref).stem}.npz")["action_exec"]
        act_diff += int(not np.array_equal(fa, fb))
    ea = {
        json.loads(l)["source_episode_id"]: json.loads(l) for l in (a / "episodes.jsonl").read_text().splitlines() if l
    }
    eb = {
        json.loads(l)["source_episode_id"]: json.loads(l) for l in (b / "episodes.jsonl").read_text().splitlines() if l
    }
    ediff = [
        e
        for e in set(ea) & set(eb)
        if (ea[e]["success"], ea[e]["end_step"], ea[e]["final_state_hash"])
        != (eb[e]["success"], eb[e]["end_step"], eb[e]["final_state_hash"])
    ]
    return {
        "check": "compare-collect",
        "decisions_compared": len(common_ids),
        "decision_mismatches": diff[:10],
        "candidate_action_mismatches": act_diff,
        "episode_mismatches": ediff,
        "ok": bool(common_ids) and not diff and not act_diff and not ediff,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("medoid-parity")
    p.add_argument("--glob", default=str(ROOT / "outputs/vlabench/full/*/medoid_h8/*/state_bank/*.npz"))
    p = sub.add_parser("sim-restore")
    p.add_argument("--track", default="T1")
    p.add_argument("--task", default="select_toy")
    p.add_argument("--episode", type=int, default=0)
    p.add_argument("--bank", default=None, help="default: old medoid_h8 state bank of that episode")
    p.add_argument("--split", type=int, default=40)
    p.add_argument("--length", type=int, default=80)
    p = sub.add_parser("server-parity")
    p.add_argument("--port", type=int, default=8730)
    p.add_argument("--track", default="T1")
    p.add_argument("--task", default="select_toy")
    p.add_argument("--episode", type=int, default=0)
    p.add_argument("--taus", default="0.5,0.3,0.7")
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--atol", type=float, default=1e-4, help="normalized-action tolerance for capture ON vs OFF")
    p = sub.add_parser("dump-request")
    p.add_argument("--track", default="T1")
    p.add_argument("--task", default="select_toy")
    p.add_argument("--episode", type=int, default=0)
    p.add_argument("--out", default=str(ROOT / "outputs/oatu/e0/request_T1_select_toy_ep00.npz"))
    p = sub.add_parser("compare-collect")
    p.add_argument("a")
    p.add_argument("b")
    for q in sub.choices.values():
        q.add_argument("--report", default=None)
    args = ap.parse_args(argv)

    t = time.time()
    if args.cmd == "medoid-parity":
        res = medoid_parity(args.glob)
    elif args.cmd == "sim-restore":
        bank = args.bank or str(
            ROOT / f"outputs/vlabench/full/{args.track}/medoid_h8/{args.task}/state_bank/"
            f"{args.task}_ep{args.episode:02d}.npz"
        )
        scratch = Path(args.report).parent if args.report else Path.cwd()
        res = sim_restore(args.track, args.task, args.episode, bank, args.split, args.length, scratch)
    elif args.cmd == "server-parity":
        res = server_parity(
            args.port,
            args.track,
            args.task,
            args.episode,
            [float(x) for x in args.taus.split(",")],
            args.steps,
            args.atol,
        )
    elif args.cmd == "dump-request":
        res = dump_request(args.track, args.task, args.episode, Path(args.out))
    else:
        res = compare_collect(Path(args.a), Path(args.b))
    res["wall_s"] = round(time.time() - t, 1)
    text = json.dumps(res, indent=2, default=str)
    print(text)
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(text + "\n")
    print(f"[E0 {args.cmd}] {'PASS' if res['ok'] else 'FAIL'}", flush=True)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
