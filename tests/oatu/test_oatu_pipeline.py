"""End-to-end E1 pipeline on the synthetic env + seeded client (CPU): collect -> branch -> headroom.

Checks: replay of the source episode from a snapshot, branch-order invariance (shuffled vs canonical candidate order
give identical outcomes), resumed collection reproduces stored snapshots, report files are written.

    .venv-vlabench/bin/python tests/oatu/test_oatu_pipeline.py
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "flowbased_aac"))

from flowbased_aac.oatu import branch, collect, headroom  # noqa: E402
from flowbased_aac.oatu.records import BranchOutcome, RecordStore  # noqa: E402


def test_pipeline():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        cdir = d / "collect"
        collect.main(["--synthetic", "--tasks", "synthetic", "--episode-ids", "0-2", "--out", str(cdir)])
        # resume determinism: forget the last episode, rerun -> its decisions are recomputed and must match
        lines = (cdir / "episodes.jsonl").read_text().splitlines()
        (cdir / "episodes.jsonl").write_text("\n".join(lines[:-1]) + "\n")
        res = collect.run(
            collect.build_parser().parse_args(
                ["--synthetic", "--tasks", "synthetic", "--episode-ids", "0-2", "--out", str(cdir)]
            )
        )
        assert res["resume_checked"] > 0

        common = ["--collect-dir", str(cdir), "--decisions", "per_episode:2", "--repeats", "2"]
        r1 = branch.run(branch.build_parser().parse_args(common + ["--out", str(d / "b1"), "--shuffle-order"]))
        branch.run(
            branch.build_parser().parse_args(
                common + ["--out", str(d / "b2"), "--no-shuffle-order", "--no-replay-source", "--recheck", "0"]
            )
        )
        assert r1["replay_unexplained"] == 0 and r1["invariance_unexplained"] == 0 and r1["new_branches"] > 0
        assert set(r1["replay_verdicts"]) == {"identical"}  # synthetic env renders deterministically
        o1 = {
            o.key: (o.terminal_success, o.end_step, o.final_state_hash)
            for o in RecordStore(d / "b1" / "outcomes.jsonl", BranchOutcome).read()
        }
        o2 = {
            o.key: (o.terminal_success, o.end_step, o.final_state_hash)
            for o in RecordStore(d / "b2" / "outcomes.jsonl", BranchOutcome).read()
        }
        assert o1 == o2, "outcomes depend on candidate execution order"
        replays = [json.loads(l) for l in (d / "b1" / "replay_checks_trace.jsonl").read_text().splitlines()]
        assert replays and all(r["accepted"] for r in replays)
        # checks-only mode on existing data: no new outcomes, checks still run
        r3 = branch.run(
            branch.build_parser().parse_args(common + ["--out", str(d / "b2"), "--checks-only", "--recheck", "1"])
        )
        assert r3["new_branches"] == 0 and r3["replay_unexplained"] == 0 and sum(r3["invariance_verdicts"].values()) > 0

        # rerunning branch skips existing keys
        assert (
            branch.run(
                branch.build_parser().parse_args(
                    common + ["--out", str(d / "b2"), "--no-replay-source", "--recheck", "0"]
                )
            )["new_branches"]
            == 0
        )
        headroom.main(["--branch-dir", str(d / "b1"), "--bootstrap", "200"])
        s = json.loads((d / "b1" / "headroom_summary.json").read_text())
        assert s["n_decisions"] > 0 and s["candidate_set"] == "subset"
        assert (d / "b1" / "REPORT_E1.md").read_text().startswith("# OATU E1")


if __name__ == "__main__":
    test_pipeline()
    print("PASS test_pipeline")
