"""Three uncertainty intervals for the residual of a selector against the risk--success calibration (K1, K3).

residual = D_obs - SLOPE * dR, where D_obs is the paired success difference against medoid_h8 on the nine tasks and dR the
held-out risk difference at the K1 probe. Normal approximation, 95%:
  (1) parametric: SE of D_obs, of the slope (bootstrap interval of the 7-arm fit) and of dR;
  (2) + structural scatter of the fitted arms around the line, 0.6 point (registered in K3);
  (3) conservative: all of the arms' scatter (1.18 points RMS) treated as structural, which counts sampling noise twice.
SEs are recovered from the 95% intervals as width / 3.92. Inputs are the registered results of K1 and analysis/m3_k3.py.
Writes results/vlabench/cluster/residual_intervals.json.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "vlabench" / "cluster" / "residual_intervals.json"
SLOPE, SLOPE_CI = -43.36, (-50.3, -36.7)  # 7-arm fit; interval: bootstrap over arms (paper, Section law)
EXTRA = {"parametric": 0.0, "structural_0.6": 0.6, "conservative_1.18": 1.18}


def se(lo: float, hi: float) -> float:
    return (hi - lo) / 3.92


def residual_intervals(d: float, d_lo: float, d_hi: float, dr: float, dr_lo: float, dr_hi: float) -> dict:
    pred = SLOPE * dr
    res = d - pred
    var = se(d_lo, d_hi) ** 2 + (dr * se(*SLOPE_CI)) ** 2 + (SLOPE * se(dr_lo, dr_hi)) ** 2
    out = {
        "pred": round(pred, 2),
        "residual": round(res, 2),
        "P_residual_ge_0": round(0.5 * math.erfc(-res / math.sqrt(2 * var)), 4),
    }  # parametric, Phi(res / sd)
    for name, extra in EXTRA.items():
        s = math.sqrt(var + extra**2)
        out[name] = [round(res - 1.96 * s, 2), round(res + 1.96 * s, 2)]
    return out


def main() -> int:
    k3 = json.loads((ROOT / "results" / "vlabench" / "cluster" / "m3_k3.json").read_text())["K3"]
    out = {
        "K1_keystone": residual_intervals(-5.93, -7.92, -3.85, 0.065, 0.059, 0.071),
        "K3_nmedoid": residual_intervals(*k3["D_metric"], *k3["dR_nmedoid"]),
    }
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
