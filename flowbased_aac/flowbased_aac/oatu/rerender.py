#!/usr/bin/env python3
"""Re-render the stored policy observations of decisions from their simulator snapshots (.venv-vlabench, CPU + EGL).

  rerender.py --collect-dir DIR [--tags pilot confirm train] [--first] [--shard K/W]

Decisions = those with a branch outcome in DIR/branches_<tag>* (any of --tags) plus, with --first, decision 0 of every
finished episode. For each: restore the snapshot, observe, write DIR/observations/<key>.npz in the format of collect.py
(rgb of cameras 0, 2, 3; state; instruction). Existing files are kept. Checks that the restored policy state equals the
state stored with the candidates; episodes whose scene is not rebuilt identically are skipped (as in branch.py).
Images match the originals up to EGL render noise (docs/archive/OATU_E0_E1.md)."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

_ROOT = Path(__file__).resolve().parents[3]
for _p in (_ROOT / "flowbased_aac", _ROOT / "external" / "openpi" / "packages" / "openpi-client" / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from flowbased_aac.oatu.collect import POLICY_CAMERAS, env_setup, policy_request  # noqa: E402
from flowbased_aac.oatu.labels import read_decisions  # noqa: E402
from flowbased_aac.oatu.records import BranchOutcome, RecordStore, file_key  # noqa: E402
from flowbased_aac.oatu.simulator_branch import SimSnapshot  # noqa: E402


def wanted(cdir: Path, tags, first: bool):
    decs = read_decisions(cdir)
    ids = set()
    for tag in tags:
        for b in sorted(cdir.glob(f"branches_{tag}*")):
            if (b / "outcomes.jsonl").exists():
                ids |= {o.decision_id for o in RecordStore(b / "outcomes.jsonl", BranchOutcome).read()}
    if first:
        ids |= {did for did, d in decs.items() if d.decision_index == 0}
    return {did: decs[did] for did in ids if did in decs}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--collect-dir", required=True)
    ap.add_argument("--tags", nargs="*", default=["pilot", "confirm", "train"])
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--shard", default=None)
    args = ap.parse_args(argv)
    cdir = Path(args.collect_dir).resolve()
    cargs = json.loads((cdir / "args.json").read_text())
    _, _, track_cfg, Env, _, open_env = env_setup(cargs["track"], cargs["tasks"], False)
    episodes = {}
    for l in (cdir / "episodes.jsonl").read_text().splitlines():
        if l.strip():
            r = json.loads(l)
            episodes[r["source_episode_id"]] = r
    todo = defaultdict(list)
    for did, d in sorted(wanted(cdir, args.tags, args.first).items()):
        if d.source_episode_id in episodes and not (cdir / "observations" / f"{file_key(did)}.npz").exists():
            todo[d.source_episode_id].append(d)
    eps = sorted(todo)
    if args.shard:
        k, w = (int(x) for x in args.shard.split("/"))
        eps = eps[k::w]
    (cdir / "observations").mkdir(exist_ok=True)
    n_ok = n_skip = n_state = 0
    for ekey in eps:
        src = episodes[ekey]
        env = open_env(Env, src["task"], track_cfg[src["task"]][src["episode"]], src["seed"])
        try:
            if env.model_signature() != todo[ekey][0].model_signature:
                n_skip += len(todo[ekey])
                print(f"[rerender] SKIP {ekey}: scene not reproducible", flush=True)
                continue
            for d in todo[ekey]:
                env.restore_snapshot(SimSnapshot.load(cdir / d.simulator_snapshot_ref))
                req, rgb, instruction = policy_request(env, False)
                state = np.asarray(req["observation/state"], dtype=np.float64)
                stored = np.load(cdir / f"candidates/{Path(d.simulator_snapshot_ref).stem}.npz")["state"]
                n_state += int(not np.array_equal(state, stored))
                tmp = cdir / "observations" / f".{file_key(d.decision_id)}.tmp.npz"
                np.savez_compressed(
                    tmp, rgb=rgb[list(POLICY_CAMERAS)], cameras=POLICY_CAMERAS, state=state, instruction=instruction
                )
                tmp.rename(cdir / "observations" / f"{file_key(d.decision_id)}.npz")
                n_ok += 1
        finally:
            env.close()
    print(json.dumps({"collect_dir": str(cdir), "written": n_ok, "skipped_scene": n_skip, "state_mismatch": n_state}))
    return int(n_state > 0)


if __name__ == "__main__":
    sys.exit(main())
