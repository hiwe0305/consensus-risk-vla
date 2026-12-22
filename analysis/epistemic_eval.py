"""E2-E3 (docs/archive/PLAN_2026-11-30.md): do reference-based uncertainty signals on frozen pi0.5 embeddings predict failure
and distribution shift on VLABench?   .venv-vlabench/bin/python analysis/epistemic_eval.py [emb.npz]

Sets (embeddings from analysis/epistemic_embed.py):
  D0  first decision of every collected episode (label: the medoid_h8 source episode fails) -- fixed window, no episode
      length artifact
  MID labelled mid-episode states (label: the medoid fails from this state; 1 or 3 rollouts)
Signals (z = z_mean; PCA to 128 dims fitted on the training / reference part only):
  knn     mean L2 distance to the 10 nearest reference states    } reference = in-distribution track T1,
  maha    Mahalanobis distance to the reference (Ledoit-Wolf)    } other episodes only
  probe   logistic regression P(fail | z), 5-fold CV grouped by episode; also leave-one-task-out and T1 -> other tracks
  spread  aleatoric baseline (median pairwise distance of the 20 noise samples)
  task    baseline: failure rate of the same (track, task) in the training folds
Metrics: AUROC (95% CI, bootstrap over episodes) and WITHIN-TASK AUROC (pairs restricted to the same track x task: what
the signal adds beyond knowing the task). OOD: AUROC of knn / maha for T1 (held-out half) vs each other track at D0.
Use: medoid advantage (y_medoid - mean y_other candidates, random8_r1) by tercile of each signal.

PRE-SET GATE G3 (written before any of these numbers existed): STOP the epistemic branch if
  within-task AUROC of `probe` (episode CV) for failure at D0 < 0.65   AND   mean OOD AUROC of `knn` at D0 < 0.70.
"""

import json
import sys
from pathlib import Path
import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "flowbased_aac"))
from flowbased_aac.oatu.labels import collect_dirs, decisions_with_labels, single_repeat_labels  # noqa: E402

RNG = np.random.default_rng(20261130)


def auroc(s, y):
    s, y = np.asarray(s, float), np.asarray(y, bool)
    p, n = s[y], s[~y]
    if len(p) == 0 or len(n) == 0:
        return np.nan
    order = np.argsort(np.concatenate([p, n]), kind="mergesort")
    ranks = np.empty(len(order))
    sv = np.concatenate([p, n])[order]
    i = 0
    while i < len(sv):  # average ranks for ties
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[: len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(n)))


def within_auroc(s, y, g):
    """Pair-weighted mean of the per-group AUROC (groups with both classes)."""
    num = den = 0.0
    for k in np.unique(g):
        m = g == k
        a = auroc(s[m], y[m])
        if np.isfinite(a):
            w = y[m].sum() * (~y[m]).sum()
            num += a * w
            den += w
    return num / den if den else np.nan


def ci(fn, ep, n=1000):
    eps = np.unique(ep)
    idx = {e: np.where(ep == e)[0] for e in eps}
    v = []
    for _ in range(n):
        take = np.concatenate([idx[e] for e in RNG.choice(eps, len(eps))])
        v.append(fn(take))
    return np.nanpercentile(v, [2.5, 97.5])


def fmt(fn, ep, n_all):
    lo, hi = ci(fn, ep)
    return f"{fn(np.arange(n_all)):.2f} [{lo:.2f}, {hi:.2f}]"


def reducer(Ztr):
    sc = StandardScaler().fit(Ztr)
    pca = PCA(n_components=min(128, len(Ztr) - 1, Ztr.shape[1]), random_state=0).fit(sc.transform(Ztr))
    return lambda Z: pca.transform(sc.transform(Z))


def density_scores(Zref, Zq):
    """(knn, maha) of the queries w.r.t. the reference."""
    f = reducer(Zref)
    R, Q = f(Zref), f(Zq)
    d = np.sqrt(((Q[:, None, :] - R[None, :, :]) ** 2).sum(-1))
    knn = np.sort(d, axis=1)[:, :10].mean(1)
    lw = LedoitWolf().fit(R)
    diff = Q - lw.location_
    return knn, np.sqrt(np.einsum("ij,jk,ik->i", diff, lw.precision_, diff))


def cv_probe(Z, y, groups, folds):
    """Out-of-fold P(fail) and the task-prior baseline; folds: array of fold ids (same for a whole group)."""
    p = np.full(len(y), np.nan)
    for k in np.unique(folds):
        tr, te = folds != k, folds == k
        if y[tr].all() or (~y[tr]).all():
            continue
        f = reducer(Z[tr])
        p[te] = LogisticRegression(C=0.1, max_iter=2000).fit(f(Z[tr]), y[tr]).predict_proba(f(Z[te]))[:, 1]
    return p


def task_prior(y, task, folds):
    p = np.full(len(y), np.nan)
    for k in np.unique(folds):
        tr, te = folds != k, folds == k
        rate = {t: y[tr & (task == t)].mean() if (tr & (task == t)).any() else y[tr].mean() for t in np.unique(task)}
        p[te] = [rate[t] for t in task[te]]
    return p


def load(path):
    E = np.load(path, allow_pickle=False)
    did = E["did"]
    pos = {d: i for i, d in enumerate(did)}
    src, state_fail, adv = {}, {}, {}
    for root, tag in (("e1/pilot", "pilot"), ("opc_confirm", "confirm")):
        decs, Q, _ = decisions_with_labels(ROOT / "outputs/oatu" / root, tag)
        for d, r in decs.items():
            state_fail[d] = Q[d][r.medoid_index] < 0.5
    Y = single_repeat_labels(ROOT / "outputs/oatu/random8_r1", "train")
    med = dict(zip(did, E["medoid"]))
    for d, ys in Y.items():
        if d in pos and int(med[d]) in ys:
            state_fail[d] = ys[int(med[d])] < 0.5
            others = [v for j, v in ys.items() if j != int(med[d])]
            if others:
                adv[d] = ys[int(med[d])] - float(np.mean(others))
    for root in ("e1/pilot", "opc_confirm", "random8_r1"):
        for c in collect_dirs(ROOT / "outputs/oatu" / root):
            for l in (c / "episodes.jsonl").read_text().splitlines():
                if l.strip():
                    r = json.loads(l)
                    src[r["source_episode_id"]] = bool(r["success"])
    return E, src, state_fail, adv


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else ROOT / "outputs/oatu/epistemic_emb.npz"
    E, src, state_fail, adv = load(path)
    Zall, ep, track, task, didx, spread, did = (
        E["z_mean"],
        E["ep"],
        E["track"],
        E["task"],
        E["decision_index"],
        E["spread"],
        E["did"],
    )
    tt = np.array([f"{a}/{b}" for a, b in zip(track, task)])
    is_t1 = np.array([t.startswith("track_1") for t in track])
    out = {}
    L = [
        "# Epistemic branch E2-E3: reference-based uncertainty on frozen pi0.5 embeddings (VLABench)",
        "",
        f"`analysis/epistemic_eval.py` on `{path}`; {len(did)} embedded states.",
        "",
    ]

    def block(name, mask, y):
        idx = np.where(mask)[0]
        Z, yy, e, g, sp = Zall[idx], y[idx], ep[idx], tt[idx], spread[idx]
        eps = np.unique(e)
        fold_of = {x: i % 5 for i, x in enumerate(RNG.permutation(eps))}
        folds = np.array([fold_of[x] for x in e])
        tasks = np.unique(task[idx])
        tfold = np.array([np.where(tasks == t)[0][0] for t in task[idx]])
        S = {
            "probe (episode CV)": cv_probe(Z, yy, e, folds),
            "probe (leave-one-task-out)": cv_probe(Z, yy, e, tfold),
            "task prior (baseline)": task_prior(yy, g, folds),
            "spread (aleatoric baseline)": sp,
        }
        t1 = is_t1[idx]
        knn, maha = np.full(len(idx), np.nan), np.full(len(idx), np.nan)
        for k in range(5):  # reference: T1 states of the other folds
            ref, q = t1 & (folds != k), folds == k
            if ref.sum() > 20 and q.any():
                knn[q], maha[q] = density_scores(Z[ref], Z[q])
        S["knn to T1 reference"], S["maha to T1 reference"] = knn, maha
        tr1 = t1 & np.isfinite(yy.astype(float))
        p_ood = np.full(len(idx), np.nan)
        if tr1.sum() > 30 and not (yy[tr1].all() or (~yy[tr1]).all()):
            f = reducer(Z[tr1])
            clf = LogisticRegression(C=0.1, max_iter=2000).fit(f(Z[tr1]), yy[tr1])
            p_ood[~t1] = clf.predict_proba(f(Z[~t1]))[:, 1]
        rows = []
        res = {}
        for k, s in S.items():
            ok = np.isfinite(s)
            a = fmt(lambda t: auroc(s[ok][t], yy[ok][t]), e[ok], ok.sum())
            w = fmt(lambda t: within_auroc(s[ok][t], yy[ok][t], g[ok][t]), e[ok], ok.sum())
            rows.append(f"| {k} | {a} | {w} |")
            res[k] = {"auroc": a, "within_task": w}
        ok = np.isfinite(p_ood)
        if ok.sum() > 30:
            a = fmt(lambda t: auroc(p_ood[ok][t], yy[ok][t]), e[ok], ok.sum())
            w = fmt(lambda t: within_auroc(p_ood[ok][t], yy[ok][t], g[ok][t]), e[ok], ok.sum())
            rows.append(f"| probe trained on T1, tested on other tracks | {a} | {w} |")
            res["probe T1->OOD"] = {"auroc": a, "within_task": w}
        L.extend(
            [
                f"## {name}: n = {len(idx)} states, {len(eps)} episodes, failure rate {yy.mean():.2f}",
                "",
                "| signal | AUROC failure | within-task AUROC |",
                "|---|---|---|",
            ]
            + rows
            + [""]
        )
        # OOD detection: T1 (held-out folds) vs each other track
        orow = []
        for trk in sorted(set(track[idx]) - {x for x in track[idx] if x.startswith("track_1")}):
            m = t1 | (track[idx] == trk)
            for nm, s in (("knn", knn), ("maha", maha)):
                okm = m & np.isfinite(s)
                orow.append((trk, nm, auroc(s[okm], ~t1[okm])))
        if orow:
            L.extend(
                [
                    "OOD detection at these states (score higher = more OOD; T1 scored against T1 states of other folds):",
                    "",
                    "| track | knn AUROC | maha AUROC |",
                    "|---|---|---|",
                ]
            )
            for trk in sorted({r[0] for r in orow}):
                d = {r[1]: r[2] for r in orow if r[0] == trk}
                L.append(f"| {trk} | {d['knn']:.2f} | {d['maha']:.2f} |")
            res["ood_knn_mean"] = float(np.mean([r[2] for r in orow if r[1] == "knn"]))
            res["ood_maha_mean"] = float(np.mean([r[2] for r in orow if r[1] == "maha"]))
            L.extend([f"| **mean** | **{res['ood_knn_mean']:.2f}** | **{res['ood_maha_mean']:.2f}** |", ""])
        out[name] = res
        return idx, S

    y_src = np.array([not src[e] for e in ep])
    block("D0 (first decision, label = source episode fails)", didx == 0, y_src)
    has = np.array([d in state_fail for d in did])
    y_state = np.array([state_fail.get(d, False) for d in did])
    idx, S = block("MID (labelled states, label = medoid fails from this state)", has, y_state)

    # use: where does choosing the medoid matter?
    a = np.array([adv.get(d, np.nan) for d in did[idx]])
    L.extend(
        [
            "## Medoid advantage (y_medoid - mean y of the other labelled candidates) by tercile of the signal (random8_r1)",
            "",
            "| signal | low | mid | high |",
            "|---|---|---|---|",
        ]
    )
    for k in ("probe (episode CV)", "knn to T1 reference", "spread (aleatoric baseline)"):
        s = S[k]
        ok = np.isfinite(s) & np.isfinite(a)
        q = np.quantile(s[ok], [1 / 3, 2 / 3])
        b = np.digitize(s[ok], q)
        L.append(
            f"| {k} | " + " | ".join(f"{a[ok][b == i].mean():+.3f} (n={int((b == i).sum())})" for i in range(3)) + " |"
        )
    d0 = out["D0 (first decision, label = source episode fails)"]
    w = float(d0["probe (episode CV)"]["within_task"].split()[0])
    o = d0.get("ood_knn_mean", float("nan"))
    verdict = "STOP" if (w < 0.65 and o < 0.70) else "CONTINUE"
    out["gate_G3"] = {"within_task_probe_D0": w, "ood_knn_mean_D0": o, "verdict": verdict}
    L.extend(
        [
            "",
            f"## Gate G3: **{verdict}** (within-task probe AUROC at D0 = {w:.2f}, threshold 0.65; mean OOD knn AUROC at D0 = "
            f"{o:.2f}, threshold 0.70; STOP only if both are below)",
            "",
        ]
    )
    (ROOT / "outputs/oatu/REPORT_EPISTEMIC.md").write_text("\n".join(L) + "\n")
    (ROOT / "outputs/oatu/epistemic_summary.json").write_text(json.dumps(out, indent=1))
    print("\n".join(L))


if __name__ == "__main__":
    main()
