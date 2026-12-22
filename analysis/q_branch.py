#!/usr/bin/env python3
"""Q1: branched rollouts from stored VLABench states (results/experiments.json, Q1).

At a decision state s of a C0 episode (pi0.5, medoid_h8), each of the 20 stored candidate chunks is executed for 8 steps
and the episode is then finished by the medoid_h8 policy itself, twice per candidate. The outcome Y[s, i, r] estimates
Q(s, a_i) of the deployed policy: the value of deviating at ONE decision and following the medoid afterwards.

  python3 analysis/q_branch.py inputs      # pick the states (fixed, before any rollout) -> data/q_branch/q_states.npz
  python3 analysis/q_branch.py calibrate   # D3 probe only (no Q1 outcome) -> results/q1b_calibration.json
  python3 analysis/q_branch.py analyse     # data/q_branch/results/*.npz -> results/q_branch.json

States: per (track, task) cell, PER_CELL draws; each draw takes j ~ U{1..J_MAX} independent of the episode, then an
episode of the cell still running at decision j (n > j, not yet used). Choosing j first keeps the medoid branch an
unbiased replay of the episodes (the event "running at j" is known at j); j ~ U{1..n-1} would depend on the future.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
BANKS = ROOT / "data" / "cluster" / "vlabench"
WORK = ROOT / "data" / "q_branch"
OUT = ROOT / "results" / "q_branch.json"
CALIB = ROOT / "results" / "q1b_calibration.json"
TRACKS = ["T1", "T2", "T3", "T4", "T6"]
ARM, H = "medoid_h8", 8
PER_CELL, J_MAX, SEED = 12, 12, 20261209
FLOOR = 0.03                       # practical headroom: 3 points of success at one decision
POS_TOL, REPLAY_TOL = 0.002, 0.05  # V1 restoration (m); V3 medoid branch vs original success (absolute)
REPS = 2000


# --------------------------------------------------------------------------- state sampling

def pick_states(eps, per_cell: int, j_max: int, seed: int):
    """eps: dicts with track, task, ep, n (decisions). Returns dicts with track, task, ep, j (sorted cells, fixed rng)."""
    rng = np.random.default_rng(seed)
    cells = {}
    for e in eps:
        cells.setdefault((e["track"], e["task"]), []).append(e)
    out = []
    for key in sorted(cells):
        used = set()
        for _ in range(per_cell):
            j = int(rng.integers(1, j_max + 1))
            pool = sorted(e["ep"] for e in cells[key] if e["n"] > j and e["ep"] not in used)
            if not pool:
                continue
            ep = int(pool[rng.integers(len(pool))])
            used.add(ep)
            out.append({"track": key[0], "task": key[1], "ep": ep, "j": j})
    return out


# --------------------------------------------------------------------------- estimators (Y: states x candidates x 2)

def crossfit_oracle(y: np.ndarray, rng=None) -> np.ndarray:
    """Per state: pick the best candidate on one rollout, score it on the other (both ways, averaged). Ties: the mean
    over the tied candidates (the exact expectation of a random tie-break); with an rng, one random draw (the rule
    registered first, kept as a check: same estimand, extra seed noise)."""
    y = np.asarray(y, dtype=float)
    out = np.empty(len(y))
    for s, ys in enumerate(y):
        v = 0.0
        for a, b in ((0, 1), (1, 0)):
            best = np.flatnonzero(ys[:, a] == ys[:, a].max())
            v += ys[best, b].mean() if rng is None else ys[best[rng.integers(len(best))], b]
        out[s] = v / 2
    return out


def values(y: np.ndarray, pick: np.ndarray):
    """Per-state value of the medoid's chunk and of a uniformly random candidate (= sample 0 in expectation)."""
    qbar = np.asarray(y, dtype=float).mean(axis=2)
    return {"med": qbar[np.arange(len(qbar)), np.asarray(pick, dtype=int)], "rand": qbar.mean(axis=1)}


def icc(y: np.ndarray) -> float:
    """Share of within-state outcome variance due to the candidate (one-way random effects, unbiased components)."""
    y = np.asarray(y, dtype=float)
    m = y.shape[2]
    qbar = y.mean(axis=2)
    w = (y.var(axis=2, ddof=1)).mean(axis=1)                       # rollout-noise variance per state
    b = qbar.var(axis=1, ddof=1) - w / m                           # candidate-value variance per state
    tot = b.mean() + w.mean()
    return float(b.mean() / tot) if tot > 0 else float("nan")


def spearman_within(scores: np.ndarray, qbar: np.ndarray):
    """Mean within-state Spearman(consensus distance, Qbar) over states where Qbar is not constant; and their count."""
    rs = [spearmanr(sc, qb)[0] for sc, qb in zip(scores, qbar) if np.ptp(qb) > 0 and np.ptp(sc) > 0]
    return (float(np.mean(rs)) if rs else float("nan")), len(rs)


def boot(fn, n: int, reps: int = REPS, seed: int = 0):
    """95% percentile CI of fn(idx) over resampled states."""
    rng = np.random.default_rng(seed)
    v = np.array([fn(rng.integers(0, n, n)) for _ in range(reps)], dtype=float)
    v = v[np.isfinite(v)]
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def grade_headroom(h: float, ci) -> str:
    if ci[0] > 0 and h >= FLOOR:
        return "HEADROOM"
    if ci[1] < FLOOR:
        return "NO_HEADROOM"
    return "INCONCLUSIVE"


def grade_consensus(ci) -> str:
    return "CONSENSUS_TRACKS" if ci[1] < 0 else "CONSENSUS_REVERSED" if ci[0] > 0 else "NO_RELATION"


def grade_validity(pos_dev_median: float, replay_diff: float, replay_ci) -> bool:
    return pos_dev_median <= POS_TOL and abs(replay_diff) <= REPLAY_TOL and replay_ci[0] <= 0 <= replay_ci[1]


# --------------------------------------------------------------------------- Q1b: micro slope vs the arm-level relation

T_C0 = 20.14          # mean decisions of the 9-task C0 (medoid_h8) episodes, fixed before Q1b (blind power note)
MACRO_SLOPE, MACRO_GAIN = -43.4, 11.1   # relation over 7 arms (9 tasks); medoid - sample0 gain (9 tasks)


def rel_and_halves(samples: np.ndarray, rng):
    """Per state: R_rel(a_i) = D_i / mean_k D_k (D_i = mean medoid-metric distance to the 19 others, first H steps),
    and the same from two disjoint halves of 9 of the others (split-half reliability)."""
    sys.path.insert(0, str(ROOT / "flowbased_aac"))
    from flowbased_aac.ccs import VARIANTS, _pose_distance
    w = VARIANTS["medoid"].rot_weight
    out = [], [], []
    for s in np.asarray(samples, dtype=np.float64)[:, :, :H]:
        P = _pose_distance(s[:, None], s[None], w, "euler")
        k = len(s)
        d, da, db = P.sum(axis=1) / (k - 1), np.empty(k), np.empty(k)
        for i in range(k):
            o = rng.permutation(np.delete(np.arange(k), i))
            half = (k - 2) // 2
            da[i], db[i] = P[i, o[:half]].mean(), P[i, o[half:2 * half]].mean()
        for lst, v in zip(out, (d, da, db)):
            lst.append(v / v.mean())
    return tuple(np.array(v) for v in out)


def held_and_observed(pool: np.ndarray, other: np.ndarray):
    """One decision, 20 + 20 independent samples. held: risk of each pool sample on other[10:], over the paper's base
    (mean risk of pool + other[:10] on the same reference). obs: the in-sample R_rel of rel_and_halves on the pool."""
    sys.path.insert(0, str(ROOT / "flowbased_aac"))
    from flowbased_aac.ccs import VARIANTS, _pose_distance
    w = VARIANTS["medoid"].rot_weight
    pool, other = (np.asarray(s, dtype=np.float64)[:, :H] for s in (pool, other))
    D = _pose_distance(np.concatenate([pool, other[:10]])[:, None], other[None, 10:], w, "euler")
    d = _pose_distance(pool[:, None], pool[None], w, "euler").sum(axis=1)
    return D[:len(pool)].mean(axis=1) / D.mean(), d / d.mean()


def slope_inflation(held: np.ndarray, obs: np.ndarray) -> float:
    """Within-state slope of the held-out R_rel on the in-sample R_rel. If Q is linear in the held-out R_rel (the axis
    of the arm-level relation) with slope b, the slope of Q on the in-sample R_rel is b times this factor."""
    return fe_slope(held, obs)


def micro_slope(y: np.ndarray, obs: np.ndarray, inflation: float) -> float:
    """Success points per unit of held-out R_rel over an episode: T_C0 * beta / inflation."""
    return 100 * T_C0 * fe_slope(y, obs) / inflation


def calibrate(out: Path = CALIB, reps: int = REPS) -> dict:
    """slope_inflation on the D3 probe (nine tasks, 40 samples per decision, each half of 20 in turn as the pool)."""
    import medoid_risk as mr
    held, obs, ep = [], [], []
    files = sorted(glob.glob(str(BANKS / "d3_probe" / "*.npz")))
    for e, f in enumerate(files):
        w = np.load(f)
        if mr.ALIAS_BACK.get(str(w["task"]), str(w["task"])) == "select_toy":
            continue
        for a, b in zip(w["stored_samples"], w["warm"]):
            for p, o in ((a, b), (b, a)):
                h, d = held_and_observed(p, o)
                held.append(h); obs.append(d); ep.append(e)
    held, obs, ep = np.array(held), np.array(obs), np.array(ep)
    rows = [np.flatnonzero(ep == e) for e in np.unique(ep)]
    ci = boot(lambda ix: slope_inflation(*(v[np.concatenate([rows[i] for i in ix])] for v in (held, obs))), len(rows), reps)
    lin, quad = fe_quadratic(held, obs)
    res = {"note": "computed without any Q1 outcome; B1 divides by slope_inflation", "episodes": len(rows), "pools": len(obs),
           "slope_inflation": slope_inflation(held, obs), "ci": ci, "held_on_obs_linear": lin, "held_on_obs_quadratic": quad}
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))
    return res


def _demean(a):
    a = np.asarray(a, dtype=float)
    return a - a.mean(axis=1, keepdims=True)


def fe_slope(y, x) -> float:
    """OLS slope of y on x with a fixed effect per state (rows)."""
    xd, yd = _demean(x), _demean(np.broadcast_to(y, np.shape(x)))
    return float((xd * yd).sum() / (xd ** 2).sum())


def fe_quadratic(y, x):
    """Within-state OLS of y on (x - 1) and (x - 1)^2: (linear, quadratic) coefficients."""
    u = np.asarray(x, dtype=float) - 1
    X = np.stack([_demean(u).ravel(), _demean(u ** 2).ravel()], axis=1)
    yd = _demean(np.broadcast_to(y, np.shape(x))).ravel()
    coef = np.linalg.lstsq(X, yd, rcond=None)[0]
    return float(coef[0]), float(coef[1])


def survival(n, j_max: int) -> np.ndarray:
    """P(n > j), j = 1..j_max, over episodes with n decisions."""
    n = np.asarray(n)
    return np.array([(n > j).mean() for j in range(1, j_max + 1)])


def grade_micro(ci) -> str:
    has_macro, has_zero = ci[0] <= MACRO_SLOPE <= ci[1], ci[0] <= 0 <= ci[1]
    if has_macro and not has_zero:
        return "CONSISTENT"
    if has_macro:
        return "CONSISTENT_WEAK"
    return "STEEPER" if ci[1] < MACRO_SLOPE else "SHALLOWER"


def q1b(z, keep, y, reps: int = REPS):
    """Q1b on the 9 non-toy tasks: micro slope T_C0 * beta on the held-out R_rel axis vs the relation; linearity; gain.
    B1 divides by the D3 slope inflation; B1_registered_first divides by the split-half reliability instead, which
    assumes independent errors, but every in-sample R_rel is built from the other candidates of the same state."""
    nine = np.array([str(t) != "select_toy" for t in z["task"][keep]])
    y9 = y[nine].mean(axis=2)
    samples, pick, js = z["samples"][keep][nine], z["pick"][keep][nine], z["j"][keep][nine]
    r, ra, rb = rel_and_halves(samples, np.random.default_rng(SEED))
    rh = np.corrcoef(_demean(ra).ravel(), _demean(rb).ravel())[0, 1]
    k = (r.shape[1] - 1) / ((r.shape[1] - 2) // 2)
    rel = k * rh / (1 + (k - 1) * rh)                               # Spearman-Brown, 9 -> 19 others
    n = len(y9)
    calib = json.loads(CALIB.read_text())
    lam = calib["slope_inflation"]

    def b1(div):
        micro = lambda ix: micro_slope(y9[ix], r[ix], div)
        ci = boot(micro, n, reps)
        return {"est": micro(np.arange(n)), "ci": ci, "macro": MACRO_SLOPE, "T_C0": T_C0, "divisor": float(div),
                "verdict": grade_micro(ci)}

    lin, quad = fe_quadratic(y9, r)
    quad_ci = boot(lambda ix: fe_quadratic(y9[ix], r[ix])[1], n, reps)
    g = 100 * (y9[np.arange(n), pick] - y9.mean(axis=1))          # one-decision medoid gain, points
    eps = [f for f in glob.glob(str(BANKS / "T*" / ARM / "*" / "state_bank" / "*.npz")) if "/select_toy/" not in f]
    w = survival([len(np.load(f)["decision_steps"]) for f in eps], J_MAX)
    gj = np.array([g[js == j].mean() if (js == j).any() else np.nan for j in range(1, J_MAX + 1)])
    return {
        "n_states": int(n), "reliability_R_rel": float(rel), "split_half_r": float(rh),
        "beta_raw_per_decision_pts": float(100 * fe_slope(y9, r)),
        "B1_micro_slope": b1(lam), "B1_registered_first": b1(rel),
        "B2_linearity": {"linear_pts": 100 * lin, "quadratic_pts": 100 * quad, "quadratic_ci_pts": [100 * c for c in quad_ci],
                         "quadratic_pts_expected_if_linear": MACRO_SLOPE / T_C0 * calib["held_on_obs_quadratic"],
                         "verdict": "NONLINEAR" if quad_ci[0] > 0 or quad_ci[1] < 0 else "LINEAR_NOT_REJECTED"},
        "B3_gain_surrogate": {"window_S_1_12": float(np.nansum(w * gj)), "G_bar_weighted": float(np.nansum(w * gj) / w[np.isfinite(gj)].sum()),
                              "T_x_G": float(T_C0 * np.nansum(w * gj) / w[np.isfinite(gj)].sum()),
                              "T_x_G_unweighted_ci": boot(lambda ix: T_C0 * g[ix].mean(), n, reps), "macro_gain": MACRO_GAIN,
                              "note": "descriptive only (blind SE ~30 points)"},
        "survival_w": w.round(4).tolist(),
    }


# --------------------------------------------------------------------------- inputs (laptop, before any rollout)

def pad_rows(rows):
    """Stack 1-D arrays of different lengths (the MuJoCo state size depends on the scene): NaN-padded + lengths."""
    length = np.array([len(r) for r in rows], dtype=np.int32)
    out = np.full((len(rows), int(length.max())), np.nan, dtype=np.float64)
    for k, r in enumerate(rows):
        out[k, : len(r)] = r
    return out, length


def bank_episodes(banks: Path = BANKS):
    eps = []
    for tr in TRACKS:
        for f in sorted(glob.glob(str(banks / tr / ARM / "*" / "state_bank" / "*.npz"))):
            stem = Path(f).stem
            task, ep = stem.rsplit("_ep", 1)
            z = np.load(f)
            eps.append({"track": tr, "task": task, "ep": int(ep), "n": int(len(z["decision_steps"])), "path": f})
    return eps


def build_inputs(out: Path = WORK / "q_states.npz") -> int:
    eps = bank_episodes()
    path = {(e["track"], e["task"], e["ep"]): e["path"] for e in eps}
    states = pick_states(eps, PER_CELL, J_MAX, SEED)
    cols = {k: [] for k in ("track", "task", "ep", "j", "seed", "mujoco_prev", "samples", "pick", "decision_step",
                            "state_j", "state_next", "orig_success", "n_decisions")}
    for s in states:
        z = np.load(path[(s["track"], s["task"], s["ep"])])
        j, n = s["j"], len(z["decision_steps"])
        for k in ("track", "task", "ep", "j"):
            cols[k].append(s[k])
        cols["seed"].append(int(z["seed"])); cols["mujoco_prev"].append(z["mujoco_state"][j - 1])
        cols["samples"].append(z["aac_samples"][j]); cols["pick"].append(int(z["picks"][j]))
        cols["decision_step"].append(int(z["decision_steps"][j])); cols["state_j"].append(z["states"][j])
        cols["state_next"].append(z["states"][j + 1] if j + 1 < n else np.full(7, np.nan, np.float32))
        cols["orig_success"].append(bool(z["success"])); cols["n_decisions"].append(n)
    out.parent.mkdir(parents=True, exist_ok=True)
    mj, mj_len = pad_rows(cols.pop("mujoco_prev"))
    np.savez_compressed(out, mujoco_prev=mj, mujoco_len=mj_len, **{k: np.asarray(v) for k, v in cols.items()})
    print(f"{len(states)} states from {len({(s['track'], s['task']) for s in states})} cells -> {out}")
    return len(states)


# --------------------------------------------------------------------------- analysis (after the rollouts)

def consensus_distances(samples: np.ndarray) -> np.ndarray:
    """Per candidate: the medoid's own score (mean distance to the others, ccs medoid metric, first H steps)."""
    sys.path.insert(0, str(ROOT / "flowbased_aac"))
    from flowbased_aac.ccs import VARIANTS, select_chunk
    return np.array([select_chunk(np.asarray(s, dtype=np.float64), H, cfg=VARIANTS["medoid"]).consensus for s in samples])


def load_results(inputs: Path, results: Path, errors: str = "drop"):
    """errors: "drop" = the registered rule (a state with any rollout that failed twice is excluded); "fail" = the
    registered sensitivity (the state is kept, each failed rollout counts as an unsuccessful episode)."""
    z = np.load(inputs)
    rows, y, prog, intent, pos, nxt, keep, errs = [], [], [], [], [], [], [], 0
    for i in range(len(z["ep"])):
        f = results / f"s{i:04d}.npz"
        if not f.exists():
            continue
        r = np.load(f)
        if r["error"].any():
            errs += 1
            if errors == "drop":
                continue
        keep.append(i); y.append(np.where(r["error"], 0, r["success"])); prog.append(r["progress"]); intent.append(r["intention"])
        pos.append(r["pos_dev"]); nxt.append(r["next_dev"])
    keep = np.array(keep, dtype=int)
    return z, keep, np.array(y, float), np.array(prog, float), np.array(intent, float), np.array(pos), np.array(nxt), errs


def missing_states(n: int, results: Path) -> list:
    """States with no result file (never finished: e.g. state 4, a simulator hang); excluded in every analysis."""
    return [i for i in range(n) if not (results / f"s{i:04d}.npz").exists()]


def same_verdicts(main: dict, other: dict) -> dict:
    changed = [k for k in main if main[k] != other[k]]
    return {"robust": not changed, "changed": changed}


def errors_as_failures(inputs: Path, results: Path, main: dict) -> dict:
    """Registered sensitivity (Q1.sensitivity): Q1 and Q1b verdicts with simulator errors counted as failures."""
    z, keep, y, *_, errs = load_results(inputs, results, errors="fail")
    n = len(keep)
    h = crossfit_oracle(y) - values(y, z["pick"][keep])["med"]
    scores, qbar = consensus_distances(z["samples"][keep]), y.mean(axis=2)
    h_est, h_ci = float(h.mean()), boot(lambda ix: h[ix].mean(), n)
    rho, _ = spearman_within(scores, qbar)
    rho_ci = boot(lambda ix: spearman_within(scores[ix], qbar[ix])[0], n)
    b = q1b(z, keep, y)
    verdicts = {"headroom": grade_headroom(h_est, h_ci), "consensus": grade_consensus(rho_ci),
                "Q1b_B1": b["B1_micro_slope"]["verdict"], "Q1b_B2": b["B2_linearity"]["verdict"]}
    return {"n_states": int(n), "states_with_errors": int(errs), "H_headroom": {"est": h_est, "ci": h_ci},
            "rho_consensus_Q": {"est": rho, "ci": rho_ci}, "B1_micro_slope": b["B1_micro_slope"], "verdicts": verdicts,
            **same_verdicts(main, verdicts)}


def dispersion_half(disp: np.ndarray, cell: np.ndarray) -> np.ndarray:
    """True = the more dispersed half of the states of its own (track, task) cell, so the split is not a task split."""
    out = np.zeros(len(disp), dtype=bool)
    for c in np.unique(cell):
        ix = np.flatnonzero(cell == c)
        out[ix] = np.argsort(np.argsort(disp[ix], kind="stable"), kind="stable") >= len(ix) / 2
    return out


def headroom_by_half(h: np.ndarray, high: np.ndarray, reps: int = REPS, j=None, cell=None) -> dict:
    """H in each half and the difference (dispersed minus concentrated); bootstrap over states inside each half.
    Dispersed states come later in the episode, so the difference is also given at equal decision index and cell."""
    a, b = h[high], h[~high]
    rng = np.random.default_rng(SEED)
    d = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(reps)]
    ci = [float(v) for v in np.percentile(d, [2.5, 97.5])]
    verdict = "MORE_WHEN_DISPERSED" if ci[0] > 0 else "LESS_WHEN_DISPERSED" if ci[1] < 0 else "NOT_SHOWN"
    adj = None
    if j is not None:
        def fit(ix):
            xs = [np.asarray(v, float)[ix] for v in (high, j, h)]
            g = np.unique(cell[ix], return_inverse=True)[1]
            x1, x2, y = [v - (np.bincount(g, v) / np.bincount(g))[g] for v in xs]
            return float(np.linalg.lstsq(np.stack([x1, x2], 1), y, rcond=None)[0][0])
        adj = {"est": fit(np.arange(len(h))), "ci": boot(fit, len(h), reps)}
    return {"dispersed": {"est": float(a.mean()), "ci": boot(lambda ix: a[ix].mean(), len(a), reps), "n": len(a)},
            "concentrated": {"est": float(b.mean()), "ci": boot(lambda ix: b[ix].mean(), len(b), reps), "n": len(b)},
            "difference": {"est": float(a.mean() - b.mean()), "ci": ci}, "difference_adjusted": adj, "verdict": verdict}


def regimes(y: np.ndarray, pick: np.ndarray, j: np.ndarray, reps: int = REPS) -> dict:
    """Descriptive split of the states. "Missed" = that candidate fails both rollouts while another one succeeds at
    least once; pure luck produces it too, so the medoid is compared with a random candidate of the same state."""
    n = len(y)
    k = y.sum(axis=(1, 2))
    dead, full = k == 0, k == y.shape[1] * y.shape[2]
    miss = (y.sum(axis=2) == 0) & ~dead[:, None]
    med, rnd = miss[np.arange(n), pick].astype(float), miss.mean(axis=1)

    def share(x):
        x = np.asarray(x, float)
        return {"est": float(x.mean()), "ci": boot(lambda ix: x[ix].mean(), len(x), reps), "n": len(x)} if len(x) else None
    return {"all_fail": share(dead), "all_succeed": share(full), "mixed": share(~dead & ~full),
            "all_fail_early": share(dead[j <= J_MAX // 2]), "all_fail_late": share(dead[j > J_MAX // 2]),
            "medoid_missed": share(med), "random_missed": share(rnd), "medoid_missed_minus_random": share(med - rnd)}


def analyse(inputs: Path = WORK / "q_states.npz", results: Path = WORK / "results", out: Path = OUT):
    z, keep, y, prog, intent, pos, nxt, errs = load_results(inputs, results)
    n = len(keep)
    pick, orig = z["pick"][keep], z["orig_success"][keep].astype(float)
    orc = crossfit_oracle(y)
    v = values(y, pick)
    qbar = y.mean(axis=2)
    scores = consensus_distances(z["samples"][keep])
    pos_med = float(np.median(pos))
    replay = v["med"] - orig
    res = {
        "n_states": int(n), "n_planned": int(len(z["ep"])), "excluded_errors": int(errs),
        "missing_states": missing_states(len(z["ep"]), results),
        "V1_pos_dev_median_m": pos_med,
        "V2_next_dev_median_m": float(np.nanmedian(nxt)) if np.isfinite(nxt).any() else None,
        "V3_replay": {"medoid_branch": float(v["med"].mean()), "original": float(orig.mean()),
                      "diff": float(replay.mean()), "ci": boot(lambda ix: replay[ix].mean(), n)},
    }
    res["valid"] = grade_validity(pos_med, res["V3_replay"]["diff"], res["V3_replay"]["ci"])
    h = orc - v["med"]
    h_reg = crossfit_oracle(y, np.random.default_rng(SEED)) - v["med"]
    h_reg_ci = boot(lambda ix: h_reg[ix].mean(), n)
    g = v["med"] - v["rand"]
    rho, n_dec = spearman_within(scores, qbar)
    rho_ci = boot(lambda ix: spearman_within(scores[ix], qbar[ix])[0], n)
    res.update({
        "V_medoid": float(v["med"].mean()), "V_random": float(v["rand"].mean()), "V_oracle_crossfit": float(orc.mean()),
        "H_headroom": {"est": float(h.mean()), "ci": boot(lambda ix: h[ix].mean(), n)},
        "H_registered_first_random_ties": {"est": float(h_reg.mean()), "ci": h_reg_ci,
                                           "verdict": grade_headroom(float(h_reg.mean()), h_reg_ci)},
        "G_medoid_vs_random": {"est": float(g.mean()), "ci": boot(lambda ix: g[ix].mean(), n)},
        "ICC": {"est": icc(y), "ci": boot(lambda ix: icc(y[ix]), n)},
        "rho_consensus_Q": {"est": rho, "ci": rho_ci, "n_decisive": int(n_dec)},
        "decisive_frac": float(np.mean(np.ptp(y.reshape(n, -1), axis=1) > 0)),
        "medoid_in_best_set": float(np.mean(qbar[np.arange(n), pick] == qbar.max(axis=1))),
        "chance_in_best_set": float(np.mean((qbar == qbar.max(axis=1, keepdims=True)).mean(axis=1))),
    })
    res["verdict_headroom"] = grade_headroom(res["H_headroom"]["est"], res["H_headroom"]["ci"])
    res["verdict_consensus"] = grade_consensus(rho_ci)
    res["Q1b"] = q1b(z, keep, y)
    cell = np.array([f"{t}/{k}" for t, k in zip(z["track"], z["task"])])
    high = dispersion_half(consensus_distances(z["samples"]).mean(axis=1), cell)[keep]     # fixed on all 598 states
    res["strata"] = {"headroom_by_dispersion": headroom_by_half(h, high, j=z["j"][keep], cell=cell[keep]),
                     "regimes": regimes(y, pick, z["j"][keep])}
    res["sensitivity_errors_as_failures"] = errors_as_failures(inputs, results, {
        "headroom": res["verdict_headroom"], "consensus": res["verdict_consensus"],
        "Q1b_B1": res["Q1b"]["B1_micro_slope"]["verdict"], "Q1b_B2": res["Q1b"]["B2_linearity"]["verdict"]})
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["inputs", "calibrate", "analyse"])
    a = ap.parse_args()
    if a.cmd == "inputs":
        build_inputs()
    elif a.cmd == "calibrate":
        calibrate()
    else:
        analyse()
    return 0


if __name__ == "__main__":
    sys.exit(main())
