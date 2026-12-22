#!/usr/bin/env python3
"""CPU self-test of the B1 chunk selection in eval_robocasa (--select): no simulator, no GPU.

1. select_index on synthetic 12-d chunks: the medoid / rejrand ignore base, torso and control-mode dims, avoid an arm
   outlier, follow the integrated (OSC delta) trajectory, and saturated actions count as executed (clipped to [-1, 1]).
2. The evaluation loop with --select on the synthetic env/server: arm names, state bank (select_index, aac_samples),
   resume, and the argument checks.

python flowbased_aac/flowbased_aac/robocasa/selftest_select.py
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "flowbased_aac"))
from flowbased_aac.robocasa import eval_robocasa as ev  # noqa: E402


def chunks(rng, n=20, h=50):
    s = np.zeros((n, h, 12))
    s[..., 0] = 0.4 + rng.normal(0, 0.02, (n, h))  # eef x delta (model order: pos 0:3, rot 3:6, grip 6)
    s[..., 1:6] = rng.normal(0, 0.02, (n, h, 5))
    s[..., 6] = -1.0
    s[..., 7:11] = rng.normal(0, 1.0, (n, h, 4))  # base / torso: large, must not matter
    s[..., 11] = rng.choice([-1.0, 1.0], (n, 1))  # control mode: must not matter
    return s


def main() -> int:
    rng = np.random.default_rng(0)
    s = chunks(rng)
    s[0, :, 1] += 0.5  # sample 0 drifts sideways: an arm outlier
    s[4, :, 7:11] += 50.0  # huge base command on sample 4: irrelevant to the arm
    m, r = ev.select_index(s, "medoid", 50), ev.select_index(s, "rejrand", 50)
    assert ev.select_index(s, "sample0", 50) == 0
    assert m != 0 and r != 0, (m, r)
    s2 = s.copy()
    s2[:, :, 7:12] = rng.normal(0, 5, s2[:, :, 7:12].shape)
    assert ev.select_index(s2, "medoid", 50) == m, "base / torso / mode dims changed the medoid"
    # clipping: a sample beyond the action bound is judged by what is executed (1.0), not by its raw value
    s3 = chunks(rng)
    s3[:, :, 0] = 0.95
    s3[7, :, 0] = 50.0  # clips to 1.0, close to the others' 0.95
    s3[9, :, 0] = -0.5  # really different
    d = ev.select_index(s3, "medoid", 50)
    assert d not in (9,), d
    # only the first h steps count: samples that differ after step 8 do not change an h = 8 medoid
    s4 = chunks(rng)
    m8 = ev.select_index(s4, "medoid", 8)
    s4[:, 8:, :6] = rng.normal(0, 0.5, s4[:, 8:, :6].shape)
    assert ev.select_index(s4, "medoid", 8) == m8
    print(
        f"[PASS] select_index: medoid {m}, rejrand {r} avoid the arm outlier; base/torso/mode ignored; clipped; first h steps"
    )

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        base = [
            "--synthetic-dry-run",
            "--tasks",
            "KettleBoiling",
            "--trials",
            "2",
            "--max-steps",
            "160",
            "--state-bank",
        ]
        for how in ("sample0", "medoid", "rejrand"):
            out = ev.run(
                ev.build_parser().parse_args(
                    base + ["--select", how, "--fixed-horizon", "50", "--output-dir", str(tmp / how)]
                )
            )
            assert out["arm"] == f"{how}_h50" and out["episodes"] == 2, out
        z = np.load(tmp / "medoid" / "state_bank" / "KettleBoiling_trial00.npz")
        assert z["aac_samples"].shape[1:] == (20, 50, 12) and len(z["select_index"]) == len(z["chunk_sizes"])
        assert all(c == 50 for c in z["chunk_sizes"][:-1])
        logs = [json.loads(l) for l in (tmp / "medoid" / "algo_log.jsonl").read_text().splitlines()]
        assert all(l["algorithm"] == "select" and l["select"] == "medoid" for l in logs)
        out = ev.run(
            ev.build_parser().parse_args(
                base
                + ["--select", "medoid", "--fixed-horizon", "50", "--trials", "3", "--resume-dir", str(tmp / "medoid")]
            )
        )
        assert out["episodes"] == 3, out
        out = ev.run(
            ev.build_parser().parse_args(
                base
                + [
                    "--select",
                    "medoid",
                    "--fixed-horizon",
                    "50",
                    "--noise-scale",
                    "0.5",
                    "--output-dir",
                    str(tmp / "cold"),
                ]
            )
        )
        assert out["arm"] == "cold50medoid_h50", out["arm"]
        for bad in (
            ["--select", "medoid"],
            ["--select", "medoid", "--fixed-horizon", "50", "--aac-selector", "fixed_10"],
        ):
            try:
                ev.run(ev.build_parser().parse_args(base + bad + ["--output-dir", str(tmp / "bad")]))
                raise AssertionError(f"accepted {bad}")
            except ValueError:
                pass
    print(
        "[PASS] evaluation loop with --select (synthetic): sample0_h50 / medoid_h50 / rejrand_h50 / cold50medoid_h50, "
        "state bank, resume, argument checks"
    )
    print("[robocasa selftest_select] ALL PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
