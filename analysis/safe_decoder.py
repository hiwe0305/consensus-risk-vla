#!/usr/bin/env python3
"""S8 (results/experiments.json): offline screen of 'safe' decoders that keep the medoid's consensus but not its two
known side effects, motion shrinkage (the medoid of a cone of rays is a short ray) and gripper minority picks (the
pose-only medoid ignores the gripper: 47 % of contested RoboCasa decisions, G1).

Every decoder returns a REAL sample of the pool (never an average), so the executed chunk is always one the policy
proposed. Inputs per decision: P (n, h, 7) samples in metric space (VLABench: absolute targets, euler; LIBERO and
RoboCasa: integrated libero_delta trajectories, rotvec, origin 0), origin (3,) = current end-effector position.
d(j, k) = mean_t ||p_jt - p_kt|| + W * angle(R_jt, R_kt), W = 0.05 m/rad (the medoid's metric, flowbased_aac/ccs.py).
L_j = path length of sample j from the origin (first jump included).

  medoid     argmin_j sum_k d(j, k)                                           (the deployed selector; reference)
  ampmedoid  medoid among samples with L >= 30th percentile of L              (H1 winner; reference only)
  GRIP       gripper vote, then medoid: keep the samples whose open/close sequence is within Hamming 1 of the per-step
             majority (steps tied 50/50 are not voted on; nobody kept -> the closest), medoid among them
             (= ccs.select_chunk with CCSConfig(lam=0, gripper_tol=1))
  RCM        rescaled-centre medoid: x_bar = mean positions (relative to origin), c = L_bar / max(L(x_bar), 0.05 L_bar),
             target x~ = c * x_bar (the mean path stretched back to the mean length: undoes the shrinkage of averaging
             directions, eta = 1 - L(x_bar)/L_bar), pick argmin_j mean_t ||x_jt - x~_t|| + W * mean_k angle(j, k)
  SAM        shape-amplitude medoid: positions rescaled to the mean length, s_j = L_bar / sqrt(L_j^2 + (0.05 L_bar)^2);
             shape_j = mean_k [mean_t ||s_j x_jt - s_k x_kt|| + W angle(j, k)], amp_j = ((L_j - L_bar) / L_bar)^2,
             pick argmin_j z(shape_j) + z(amp_j)  (z within the candidate set; constant -> 0)
  RCM+GRIP, SAM+GRIP   gripper vote first, then the decoder inside the kept set
A static pool (L_bar < 1e-6 m) gives the medoid (of the kept set) for RCM and SAM.

Metrics (pool = samples[0:10] selects, reference = samples[10:20] is held out, as in H1):
  path_ratio    per episode sum_d path(pick_d) / sum_d mean_pool path, then mean over episodes (ccs.path_length)
  R_rel         per decision mean_ref d(pick, r) / mean_pool mean_ref d(p, r); mean per episode, then over episodes
  off_majority  share of contested decisions (the 20 samples disagree on the open/close sequence over h) in which the
                pick departs from the per-step majority of all 20 at some step (G1 definition)
  agree         share of decisions where the pick equals the medoid

RULE (registered as S8 before the first run of this script, 10/12/2026). A decoder passes if
  P1  path_ratio in [0.97, 1.05] on robocasa_h50 AND robocasa_h25
  P2  R_rel(vlabench_other9) <= R_rel_medoid(vlabench_other9) + 0.03
  P3  R_rel(libero10) <= R_rel_medoid(libero10) + 0.03 AND path_ratio(libero10) in [0.97, 1.05]
  P4  off_majority <= 0.25 on robocasa_h50 AND robocasa_h25
Winner: the lowest vlabench_other9 R_rel among decoders passing P1-P4; differences < 0.005 go to the simpler one, in
the order GRIP < RCM < SAM < RCM+GRIP < SAM+GRIP. If none passes all four: the best (same ordering) among those
passing P1-P3 goes forward, flagged as not fixing the gripper. If none passes P1-P3: winner null, no closed loop.
vlabench_toy is reported only: offline screening cannot show toy safety (H1 passed offline and hurt select_toy in
closed loop), so the closed-loop run must include it.

  python analysis/safe_decoder.py    ->  results/safe_decoder_offline.json
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import glob
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "flowbased_aac"))
from flowbased_aac.ccs import _gripper_open, _integrate_libero, _pose_distance, path_length  # noqa: E402

W = 0.05
EPS_L = 0.05
STATIC = 1e-6
ARM_IDX = np.r_[0:3, 3:6, 6]
REFS = ["medoid", "ampmedoid"]
ORDER = ["GRIP", "RCM", "SAM", "RCM+GRIP", "SAM+GRIP"]
BAND = (0.97, 1.05)
DR = 0.03
OFF_MAX = 0.25
TIE = 0.005
OUT = ROOT / "results" / "safe_decoder_offline.json"
D = ROOT / "data" / "cluster"


def _z(x: np.ndarray) -> np.ndarray:
    sd = x.std()
    return np.zeros_like(x) if sd < 1e-9 else (x - x.mean()) / sd


def _rot_mode(space: str) -> str:
    return "rotvec" if space == "libero_delta" else "euler"


def _lengths(rel: np.ndarray) -> np.ndarray:
    """(..., h, 3) positions relative to the origin -> (...) path length with the first jump from the origin."""
    steps = np.concatenate([np.zeros_like(rel[..., :1, :]), rel], axis=-2)
    return np.linalg.norm(np.diff(steps, axis=-2), axis=-1).sum(axis=-1)


def mean_to_others(D: np.ndarray) -> np.ndarray:
    """Row means of a pairwise distance matrix without the zero diagonal."""
    return D.sum(axis=1) / max(len(D) - 1, 1)


def _grip_keep(P: np.ndarray, space: str) -> np.ndarray:
    grip = _gripper_open(P, space).astype(int)
    frac = grip.mean(axis=0)
    majority, decided = (frac > 0.5).astype(int), frac != 0.5
    ham = (np.abs(grip - majority[None]) * decided[None]).sum(axis=1)
    keep = np.flatnonzero(ham <= 1)
    return keep if keep.size else np.flatnonzero(ham == ham.min())


def pick_all(P: np.ndarray, origin: np.ndarray, space: str) -> dict:
    """Index (into P) chosen by every decoder."""
    P = np.asarray(P, np.float64)
    mode = _rot_mode(space)
    rel = P[..., :3] - np.asarray(origin, np.float64)[None, None]
    Dpos = np.linalg.norm(rel[:, None] - rel[None], axis=-1).mean(axis=-1)
    Q = np.array(P, copy=True); Q[..., :3] = 0.0
    Rot = _pose_distance(Q[:, None], Q[None], 1.0, mode)  # mean geodesic angle (rad)
    Dfull = Dpos + W * Rot
    L = _lengths(rel)

    def medoid(k):
        return int(k[np.argmin(Dfull[np.ix_(k, k)].sum(axis=1))])

    def rcm(k):
        Lb = L[k].mean()
        if Lb < STATIC:
            return medoid(k)
        xb = rel[k].mean(axis=0)
        xt = xb * Lb / max(float(_lengths(xb)), EPS_L * Lb)
        score = np.linalg.norm(rel[k] - xt[None], axis=-1).mean(axis=-1) + W * mean_to_others(Rot[np.ix_(k, k)])
        return int(k[np.argmin(score)])

    def sam(k):
        Lb = L[k].mean()
        if Lb < STATIC or k.size < 2:
            return medoid(k)
        sc = rel[k] * (Lb / np.sqrt(L[k] ** 2 + (EPS_L * Lb) ** 2))[:, None, None]
        Ds = np.linalg.norm(sc[:, None] - sc[None], axis=-1).mean(axis=-1) + W * Rot[np.ix_(k, k)]
        shape = Ds.sum(axis=1) / (k.size - 1)
        amp = ((L[k] - Lb) / Lb) ** 2
        return int(k[np.argmin(_z(shape) + _z(amp))])

    allk = np.arange(len(P))
    gk = _grip_keep(P, space)
    out = {"medoid": medoid(allk), "GRIP": medoid(gk), "RCM": rcm(allk), "SAM": sam(allk),
           "RCM+GRIP": rcm(gk), "SAM+GRIP": sam(gk)}
    out["ampmedoid"] = out["medoid"] if L.max() < STATIC else medoid(np.flatnonzero(L >= np.quantile(L, 0.3)))
    return out


def pick(P: np.ndarray, name: str, origin: np.ndarray, space: str) -> int:
    return pick_all(P, origin, space)[name]


def off_majority(g_open: np.ndarray, idx: int, skip_ties: bool = False) -> bool:
    """Does sample idx depart from the per-step majority at some step? Exact ties count as open (G1 definition, the one
    P4 was registered with) or, with skip_ties, express no majority (as in the gripper vote of ccs)."""
    g = np.asarray(g_open, bool)
    frac = g.mean(axis=0)
    return bool(((g[idx] != (frac >= 0.5)) & ((frac != 0.5) | (not skip_ties))).any())


def _v(x):
    return x[0] if isinstance(x, (list, tuple)) else x


def passes(m: dict, ref: dict) -> dict:
    """m: group -> {path_ratio, R_rel, off_majority} (scalars or [point, lo, hi]); ref: medoid R_rel per group."""
    band = lambda g: BAND[0] <= _v(m[g]["path_ratio"]) <= BAND[1]
    rc = ("robocasa_h50", "robocasa_h25")
    return {"P1": all(band(g) for g in rc),
            "P2": _v(m["vlabench_other9"]["R_rel"]) <= ref["vlabench_other9"] + DR,
            "P3": _v(m["libero10"]["R_rel"]) <= ref["libero10"] + DR and band("libero10"),
            "P4": all(_v(m[g]["off_majority"]) <= OFF_MAX for g in rc)}


def winner(res: dict) -> dict:
    ref = {g: _v(res[g]["medoid"]["R_rel"]) for g in ("vlabench_other9", "libero10")}
    checks = {k: passes({g: res[g][k] for g in ("robocasa_h50", "robocasa_h25", "vlabench_other9", "libero10")}, ref)
              for k in ORDER}

    def best(names):
        if not names:
            return None
        b = min(_v(res["vlabench_other9"][k]["R_rel"]) for k in names)
        return next(k for k in ORDER if k in names and _v(res["vlabench_other9"][k]["R_rel"]) < b + TIE)

    full = [k for k in ORDER if all(checks[k].values())]
    partial = [k for k in ORDER if checks[k]["P1"] and checks[k]["P2"] and checks[k]["P3"]]
    w = best(full)
    return {"checks": checks, "passing_all": full, "passing_P1_P3": partial,
            "winner": w if w else best(partial), "winner_fixes_gripper": bool(w)}


# ---------------------------------------------------------------- banks

def _episode(args) -> dict:
    f, kind, h = args
    z = np.load(f)
    S = np.asarray(z["aac_samples"], np.float64)
    if kind == "vlabench":
        raw = S[..., :7]
        metric, space = raw, "absolute"
        origins = np.asarray(z["states"], np.float64)[:, :3]
    else:
        raw = np.clip(S[..., ARM_IDX] if kind == "robocasa" else S[..., :7], -1.0, 1.0)
        metric, space = _integrate_libero(raw), "libero_delta"
        origins = np.zeros((len(S), 3))
    names = REFS + ORDER
    acc = {k: {"path": 0.0, "R": [], "off": 0, "off_skip": 0, "agree": 0} for k in names}
    mean_path, contested = 0.0, 0
    for d in range(len(S)):
        pool, ref = metric[d, :10, :h], metric[d, 10:20, :h]
        picks = pick_all(pool, origins[d], space)
        pl = path_length(raw[d, :10], h, space)
        R = _pose_distance(ref[None], pool[:, None], W, _rot_mode(space)).mean(axis=1)
        g = _gripper_open(metric[d, :, :h], space)
        cont = bool((g != g[0][None]).any())
        contested += cont
        mean_path += pl.mean()
        for k in names:
            j = picks[k]
            a = acc[k]
            a["path"] += pl[j]; a["R"].append(R[j] / R.mean()); a["agree"] += j == picks["medoid"]
            a["off"] += cont and off_majority(g, j)
            a["off_skip"] += cont and off_majority(g, j, skip_ties=True)
    return {"decisions": len(S), "contested": contested,
            **{k: {"path_ratio": a["path"] / max(mean_path, 1e-12), "R_rel": float(np.mean(a["R"])), "off": a["off"], "off_skip": a["off_skip"],
                   "agree": a["agree"]} for k, a in acc.items()}}


def summarise(eps: list, rng) -> dict:
    n_dec = sum(e["decisions"] for e in eps); n_cont = sum(e["contested"] for e in eps)
    bs = lambda x: np.percentile(rng.choice(x, size=(2000, len(x))).mean(axis=1), [2.5, 97.5]).round(4).tolist()
    out = {"episodes": len(eps), "decisions": n_dec, "contested_decisions": n_cont}
    for k in REFS + ORDER:
        pr = np.array([e[k]["path_ratio"] for e in eps]); rr = np.array([e[k]["R_rel"] for e in eps])
        out[k] = {"path_ratio": [round(float(pr.mean()), 4), *bs(pr)], "R_rel": [round(float(rr.mean()), 4), *bs(rr)],
                  "off_majority": round(sum(e[k]["off"] for e in eps) / max(n_cont, 1), 4),
                  "off_majority_skip_ties": round(sum(e[k]["off_skip"] for e in eps) / max(n_cont, 1), 4),
                  "agree": round(sum(e[k]["agree"] for e in eps) / max(n_dec, 1), 4)}
    return out


def _files(pattern: str, exclude: str = "", include: str = "") -> list:
    fs = [f for f in sorted(glob.glob(pattern)) if not f.endswith(".tmp.npz")]
    return [f for f in fs if (not exclude or exclude not in f) and (not include or include in f)]


GROUPS = {  # name -> (files, kind, h)
    "vlabench_other9": (lambda: _files(str(D / "vlabench/T*/medoid_h8/*/state_bank/*.npz"), exclude="/select_toy/"),
                        "vlabench", 8),
    "vlabench_toy": (lambda: _files(str(D / "vlabench/T*/medoid_h8/*/state_bank/*.npz"), include="/select_toy/"),
                     "vlabench", 8),
    "libero10": (lambda: _files(str(D / "libero/libero_10/medoid_h8/state_bank/*.npz")), "libero", 8),
    "robocasa_h50": (lambda: _files(str(D / "robocasa/medoid_h50/*/state_bank/*.npz")), "robocasa", 50),
    "robocasa_h25": (lambda: _files(str(D / "robocasa/medoid_h25/*/state_bank/*.npz")), "robocasa", 25),
}


def main() -> int:
    rng = np.random.default_rng(0)
    res = {}
    with ProcessPoolExecutor(max_workers=8) as ex:
        for g, (files, kind, h) in GROUPS.items():
            fs = files()
            eps = list(ex.map(_episode, [(f, kind, h) for f in fs], chunksize=8))
            res[g] = summarise(eps, rng)
            print(f"== {g} ({res[g]['episodes']} episodes, {res[g]['decisions']} decisions, "
                  f"{res[g]['contested_decisions']} contested)", flush=True)
            for k in REFS + ORDER:
                r = res[g][k]
                print(f"   {k:9s} path {r['path_ratio']}  R_rel {r['R_rel']}  off {r['off_majority']}  "
                      f"agree {r['agree']}", flush=True)
    res["rule"] = winner(res)
    print("rule:", json.dumps(res["rule"]))
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
