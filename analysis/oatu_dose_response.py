"""Outcome vs distance to the medoid (dose-response), outlier rate, per-decision medoid advantage, on the OATU branch
datasets (docs/OUTLIER_REJECTION_idea.md). .venv-vlabench/bin/python analysis/oatu_dose_response.py"""

import sys
import numpy as np
from pathlib import Path

sys.path.insert(0, "flowbased_aac")
from flowbased_aac.ccs import VARIANTS, _pose_distance
from flowbased_aac.oatu.labels import (
    cluster_ci,
    collect_dirs,
    decisions_with_labels,
    read_decisions,
    single_repeat_labels,
)

W = VARIANTS["medoid"].rot_weight


def dists(c, d):
    a = np.load(c / f"candidates/{Path(d.simulator_snapshot_ref).stem}.npz")["action_exec"][:, : d.h]
    D = _pose_distance(a[:, None], a[None, :], W, "euler")  # (N, N)
    dm = D[:, d.medoid_index]
    grip = a[..., 6] >= 0.1
    gdis = (grip != grip[d.medoid_index][None]).mean(1)  # fraction of steps with a different gripper cmd
    return dm, gdis


rows = []  # per (decision, candidate): set, ep, phase, is_med, d, dnorm, outlier, gdis, y, ymed


def add(setname, did, c, d, ys):
    dm, gdis = dists(c, d)
    others = np.delete(dm, d.medoid_index)
    med, mad = np.median(others), np.median(np.abs(others - np.median(others))) + 1e-9
    rank = np.argsort(np.argsort(dm))
    for j, y in ys.items():
        if j >= len(dm):
            continue
        rows.append(
            dict(
                set=setname,
                did=did,
                ep=d.source_episode_id,
                phase=d.strata.get("phase"),
                j=j,
                is_med=j == d.medoid_index,
                d=dm[j],
                z=(dm[j] - med) / mad,
                rank=int(rank[j]),
                gdis=gdis[j],
                y=y,
                ymed=ys[d.medoid_index],
                eps=float((others > med + 3 * mad).mean()),
            )
        )


# train: 1 rollout per candidate
TRAIN = Path("outputs/oatu/random8_r1")
Y = single_repeat_labels(TRAIN, "train")
for c in collect_dirs(TRAIN):
    for did, d in read_decisions(c).items():
        if did in Y:
            add("train", did, c, d, Y[did])
# pilot: Q = mean of 3
pdecs, Q, cdir = decisions_with_labels(Path("outputs/oatu/e1/pilot"), "pilot")
for did, d in pdecs.items():
    add("pilot", did, cdir[did], d, Q[did])
R = lambda s: [r for r in rows if r["set"] == s]
ci = lambda rs, key=lambda r: r["y"] - r["ymed"]: cluster_ci([key(r) for r in rs], [r["ep"] for r in rs], 2000, 0)
f = lambda c: f"{c['mean']:+.3f} [{c['lo']:+.3f}, {c['hi']:+.3f}] n={c['n']}"
for s in ("train", "pilot"):
    rs = [r for r in R(s) if not r["is_med"]]
    print(
        f"== {s}: non-medoid candidates {len(rs)}; mean eps(outlier rate, z>3) {np.mean([r['eps'] for r in rs]):.3f}; median d {np.median([r['d'] for r in rs]) * 1000:.1f} mm"
    )
    print("  all non-medoid: y - y_med", f(ci(rs)))
    for lo, hi in ((-9, 0), (0, 1), (1, 3), (3, 6), (6, 1e9)):
        g = [r for r in rs if lo <= r["z"] < hi]
        if len(g) > 30:
            print(f"  z in [{lo},{hi}): share {len(g) / len(rs):.2f}  y - y_med {f(ci(g))}")
    for name, g in (
        ("gripper differs >=1 step", [r for r in rs if r["gdis"] > 0]),
        ("gripper same", [r for r in rs if r["gdis"] == 0]),
    ):
        print(f"  {name}: share {len(g) / len(rs):.2f}  y - y_med {f(ci(g))}")
    for ph in sorted({r["phase"] for r in rs}):
        g = [r for r in rs if r["phase"] == ph]
        if len(g) > 100:
            print(f"  phase {ph}: y - y_med {f(ci(g))}")
