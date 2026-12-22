#!/usr/bin/env python3
"""L3a (post hoc, descriptive, 07/12): how much does the medoid centre the chunk on clean LIBERO-10, and what slope does
the observed gain imply?

Same construction as R1 (analysis/robocasa_risk.py, imported, not modified): from the 20 samples each bank stores per
decision, pool = samples[0:10], reference = samples[10:20], dR = R_rel(sample0) - R_rel(medoid_10). LIBERO actions are
delta (dpos, drot, gripper), integrated into poses as the medoid_h8 arm does (libero_delta), rotvec geodesic, h = 8.
Banks: L2 libclu arms (data/cluster/libero/libero_10/<arm>/state_bank). The implied slope per unit of R_rel is
gain(medoid - sample0, 20 samples) / dR, next to the same quantity on VLABench (C4 +12.3 / R1 dR) and RoboCasa (H1, 500
pairs). Caveat: clean LIBERO-10 is at 93-96% success, so the gain is bounded by the ceiling.

  python analysis/libero_risk.py          ->  results/libero/cluster/L3a_risk.json
  python analysis/libero_risk.py --pi0    ->  results/libero/cluster_pi0/L3b_risk.json  (L3b: pi0_libero, registered
                                              criteria S1 / S2 of experiments.json L3)
"""

from __future__ import annotations

import glob
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "flowbased_aac"))
import build_readme as br  # noqa: E402
import robocasa_risk as rr  # noqa: E402
from flowbased_aac.ccs import _integrate_libero  # noqa: E402

LIB = ROOT / "data" / "cluster" / "libero" / "libero_10"
OUT = ROOT / "results" / "libero" / "cluster" / "L3a_risk.json"
VLA_SLOPE, L3A_SLOPE = 52.4, 11.9  # registered in experiments.json L3 (same R1 construction)


def implied_slope(diff: float, lo: float, hi: float, dR: float) -> tuple:
    """(slope, CI low, CI high) of -gain / dR; the CI ignores the (small) uncertainty of dR."""
    if not dR > 0:
        raise ValueError(f"dR must be positive, got {dR}")
    return round(-diff / dR, 1), round(-hi / dR, 1), round(-lo / dR, 1)


def libero_banks(arm: str, lib: Path = LIB):
    for f in sorted(glob.glob(str(lib / arm / "state_bank" / "*.npz"))):
        if f.endswith(".tmp.npz"):
            continue
        z = np.load(f)
        yield f, [_integrate_libero(np.clip(np.asarray(s, np.float64)[..., :7], -1.0, 1.0)) for s in z["aac_samples"]]


def main_pi0() -> int:
    """L3b: dR from the pi0 sample0_h8 banks, gain medoid - sample0 (500 pairs), criteria S1 / S2."""
    rng = np.random.default_rng(0)
    data = br.Data(json.loads((ROOT / "results" / "experiments.json").read_text()))
    d = rr.collect(
        libero_banks("sample0_h8", ROOT / "data" / "cluster" / "libero_pi0" / "libero_10"), {"h8": (8, "rotvec")}
    )["h8"]
    g = {k: rr.boot(v, rng) for k, v in d.items()}
    dR = rr.boot(np.subtract(d["sample0"], d["medoid_10"]), rng)
    c = br.compare(data, "libpi0:medoid_h8", "libpi0:sample0_h8")
    res = {
        "groups": {
            "libero_pi0_sample0_h8_banks": {**g, "episodes": len(d["sample0"]), "dR_sample0_minus_medoid10": dR}
        },
        "gain": {k: c[k] for k in ("n", "diff", "lo", "hi", "p", "ra", "rb")},
    }
    res["validity_V"] = 60 <= c["rb"] <= 97
    res["S1_vlabench_slope_rejected"] = {
        "threshold": round(VLA_SLOPE * dR[0], 2),
        "ci_hi": c["hi"],
        "pass": c["hi"] < VLA_SLOPE * dR[0],
    }
    res["S2_matches_L3a"] = {
        "predicted": round(L3A_SLOPE * dR[0], 2),
        "ci": [c["lo"], c["hi"]],
        "pass": c["lo"] <= L3A_SLOPE * dR[0] <= c["hi"],
    }
    sl, slo, shi = implied_slope(c["diff"], c["lo"], c["hi"], dR[0])
    res["implied_slope"], res["implied_slope_ci"] = sl, [slo, shi]
    # post hoc (review 08/12): the registered 52.4 divides the all-task C4 gain by a 9-task dR; on 9 tasks it is 47.3
    res["S1_post_hoc_9task_slope"] = {"threshold": round(47.3 * dR[0], 2), "pass": c["hi"] < 47.3 * dR[0]}
    out = ROOT / "results" / "libero" / "cluster_pi0" / "L3b_risk.json"
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "groups"}, indent=1), "\ndR", dR)
    return 0


def main() -> int:
    if "--pi0" in sys.argv:
        return main_pi0()
    rng = np.random.default_rng(0)
    reg = json.loads((ROOT / "results" / "experiments.json").read_text())
    data = br.Data(reg)
    res: dict = {
        "construction": "R1: pool = samples[0:10], reference = samples[10:20], h = 8, libero_delta, rotvec",
        "groups": {},
    }
    for arm in ("sample0_h8", "medoid_h8"):
        d = rr.collect(libero_banks(arm), {"h8": (8, "rotvec")})["h8"]
        g = {k: rr.boot(v, rng) for k, v in d.items()}
        g["episodes"] = len(d["sample0"])
        g["dR_sample0_minus_medoid10"] = rr.boot(np.subtract(d["sample0"], d["medoid_10"]), rng)
        res["groups"][f"libero_{arm}_banks"] = g
    r1 = json.loads((ROOT / "results" / "robocasa" / "cluster" / "R1_risk.json").read_text())["groups"]
    v9 = br.compare(data, "vclu:medoid_h8", "vclu:sample0_h8", {"exclude_tasks": ["select_toy"]})
    gains = {
        "vlabench_pi05_all_tasks_gain": (rr.C4_GAIN, r1["vlabench_h8"]["dR_sample0_minus_medoid10"][0]),
        "vlabench_pi05_9tasks": (v9["diff"], r1["vlabench_h8"]["dR_sample0_minus_medoid10"][0]),
        "robocasa_h50": (
            br.compare(data, "rcclu:medoid_h50", "rcclu:fixed_50")["diff"],
            r1["robocasa_h50"]["dR_sample0_minus_medoid10"][0],
        ),
    }
    c = br.compare(data, "libclu:medoid_h8", "libclu:sample0_h8")
    dR = res["groups"]["libero_sample0_h8_banks"]["dR_sample0_minus_medoid10"]
    gains["libero_clean"] = (c["diff"], dR[0])
    res["libero_gain"] = {k: c[k] for k in ("n", "diff", "lo", "hi", "ra", "rb")}
    res["implied_slope_per_unit_R"] = {
        k: {"gain": round(g, 2), "dR": round(r, 4), "slope": round(-g / r, 1)} for k, (g, r) in gains.items()
    }
    res["implied_slope_ci_libero"] = list(implied_slope(c["diff"], c["lo"], c["hi"], dR[0])[1:])
    # RoboCasa with CIs (review 08/12): medoid (bank dR of R1) and ampmedoid (offline dR of H1_offline.json, V2_band30)
    off = json.loads((ROOT / "results" / "robocasa" / "cluster" / "H1_offline.json").read_text())["robocasa"]
    rc = {
        "medoid_h50": (
            br.compare(data, "rcclu:medoid_h50", "rcclu:fixed_50"),
            r1["robocasa_h50"]["dR_sample0_minus_medoid10"][0],
        ),
        "ampmedoid_h50": (
            br.compare(data, "rcclu:ampmedoid_h50", "rcclu:fixed_50"),
            off["sample0"]["R_rel"][0] - off["V2_band30"]["R_rel"][0],
        ),
    }
    res["robocasa_slopes"] = {
        k: {
            "gain": [round(c2["diff"], 1), round(c2["lo"], 1), round(c2["hi"], 1)],
            "dR": round(r, 4),
            "slope_ci": list(implied_slope(c2["diff"], c2["lo"], c2["hi"], r)),
        }
        for k, (c2, r) in rc.items()
    }
    print(json.dumps(res, indent=1))
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
