"""Feasibility probe: aleatoric vs epistemic-style signals of the frozen pi0.5 at the 198 E1 pilot decisions (GPU only).
XLA_FLAGS=--xla_gpu_autotune_level=0 .venv-openpi/bin/python analysis/epistemic_probe.py [out.json]

Signals per decision (distances: ccs pose metric on the first h = 8 actions, metres):
  alea_spread   median pairwise distance of the 20 stored noise samples (what AAC / DUAC-style signals see)
  alea_outlier  fraction of stored samples with z > 3 w.r.t. the medoid
  epi_noise     zero-noise chunk under 3 pixel-noise views (sigma = 2) vs the original view: mean distance
  epi_shift     zero-noise chunk under 3 image shifts (<= 4 px, edge padded) vs the original view
  epi_prompt    (not here: needs paraphrases)
  flow_resid    flow-matching residual of the zero-noise chunk a0: mean_{t, eps} |u(x_t, t) - (eps - a0)|^2 on the 7
                real action dims, x_t = t eps + (1 - t) a0, t in {0.25, 0.5, 0.75}, 4 eps each
The zero-noise chunk removes sampling noise, so its change across equivalent views measures sensitivity to the
observation (an epistemic proxy), separately from the spread across noise (aleatoric).
Targets: Q_medoid >= 0.5 (3 rollouts from this state), source-episode success, OOD track (not T1).
"""

import json
import sys
import types
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "flowbased_aac", ROOT / "adaptive_action_chunking" / "tools", ROOT / "external" / "openpi" / "src"):
    sys.path.insert(0, str(p))
import jax
import jax.numpy as jnp
from openpi.models import model as _model, pi0 as _pi0
from openpi.shared import nnx_utils
from flowbased_aac.ccs import VARIANTS, _pose_distance
from flowbased_aac.oatu.labels import decisions_with_labels
from flowbased_aac.oatu.seeding import deterministic_seed
from flowbased_aac.vlabench.serve import DEFAULT_CKPT, load_base_policy

W = VARIANTS["medoid"].rot_weight
H8 = 8
DA = 7
TS = np.repeat(np.array([0.25, 0.5, 0.75], np.float32), 4)  # 12 (t, eps) pairs


def _prefix(self, observation, n):
    observation = _model.preprocess_observation(None, observation, train=False)
    pt, pm, pa = self.embed_prefix(observation)
    _, kv = self.PaliGemma.llm([pt, None], mask=_pi0.make_attn_mask(pm, pa), positions=jnp.cumsum(pm, axis=1) - 1)
    kv = jax.tree.map(lambda x: jnp.broadcast_to(x, (x.shape[0], n, *x.shape[2:])), kv)
    pm = jnp.broadcast_to(pm, (n, pm.shape[1]))
    observation = jax.tree.map(lambda x: jnp.broadcast_to(x, (n, *x.shape[1:])), observation)

    def u(x_t, t):  # t (n,)
        st, sm, sa, ad = self.embed_suffix(observation, x_t, t)
        att = jnp.concatenate(
            [jnp.broadcast_to(pm[:, None, :], (n, st.shape[1], pm.shape[1])), _pi0.make_attn_mask(sm, sa)], axis=-1
        )
        pos = jnp.sum(pm, axis=-1)[:, None] + jnp.cumsum(sm, axis=-1) - 1
        (_, so), _ = self.PaliGemma.llm([None, st], mask=att, positions=pos, kv_cache=kv, adarms_cond=[None, ad])
        return self.action_out_proj(so[:, -self.action_horizon :])

    return u


def zero_chunk(self, observation, *, num_steps=10):
    """(x0 (1, H, D) from zero initial noise)."""
    u = _prefix(self, observation, 1)
    dt = -1.0 / num_steps
    x0, _ = jax.lax.while_loop(
        lambda c: c[1] >= -dt / 2,
        lambda c: (c[0] + dt * u(c[0], jnp.broadcast_to(c[1], (1,))), c[1] + dt),
        (jnp.zeros((1, self.action_horizon, self.action_dim)), 1.0),
    )
    return x0


def flow_residual(self, observation, a0, eps, t):
    """a0 (H, D), eps (n, H, D), t (n,) -> mean squared flow-matching residual on the real action dims, per pair."""
    n = eps.shape[0]
    u = _prefix(self, observation, n)
    x_t = t[:, None, None] * eps + (1 - t[:, None, None]) * a0[None]
    r = u(x_t, t) - (eps - a0[None])
    return jnp.mean(jnp.square(r[..., :DA]), axis=(1, 2))


def views(rgb, did):
    """3 pixel-noise views (sigma 2) and 3 shifted views (each camera shifted by up to 4 px, edge padded)."""
    out = {"noise": [], "shift": []}
    for k in range(3):
        rng = np.random.default_rng(deterministic_seed(20261130, "epi_noise", did, k))
        out["noise"].append(
            np.clip(np.rint(rgb.astype(np.float64) + rng.normal(0, 2.0, rgb.shape)), 0, 255).astype(np.uint8)
        )
        rng = np.random.default_rng(deterministic_seed(20261130, "epi_shift", did, k))
        sh = []
        for cam in rgb:
            dy, dx = (int(v) for v in rng.integers(-4, 5, 2))
            pad = np.pad(cam, ((4, 4), (4, 4), (0, 0)), mode="edge")
            sh.append(pad[4 + dy : 4 + dy + cam.shape[0], 4 + dx : 4 + dx + cam.shape[1]])
        out["shift"].append(np.stack(sh))
    return out


def main():
    decs, Q, cdir = decisions_with_labels(ROOT / "outputs/oatu/e1/pilot", "pilot")
    episodes = {}
    for c in set(cdir.values()):
        for l in (c / "episodes.jsonl").read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                episodes[r["source_episode_id"]] = r
    policy = load_base_policy(DEFAULT_CKPT, 0)
    model = policy._model
    f_zero = nnx_utils.module_jit(types.MethodType(zero_chunk, model))
    f_res = nnx_utils.module_jit(types.MethodType(flow_residual, model))
    rows = []
    for i, (did, d) in enumerate(sorted(decs.items())):
        c = cdir[did]
        obs = np.load(c / d.observation_ref)
        cand = np.load(c / f"candidates/{Path(d.simulator_snapshot_ref).stem}.npz")

        def run(rgb):
            req = {
                "observation/image": rgb[1],
                "observation/second_image": rgb[0],
                "observation/wrist_image": rgb[2],
                "observation/state": obs["state"],
                "prompt": str(obs["instruction"]),
            }
            inputs = policy._input_transform(jax.tree.map(lambda x: x, req))
            batch = _model.Observation.from_dict(jax.tree.map(lambda x: jnp.asarray(x)[None], inputs))
            x0 = np.asarray(f_zero(batch))
            ex = np.asarray(
                policy._output_transform({"state": np.asarray(inputs["state"]), "actions": x0[0]})["actions"],
                np.float64,
            )
            return batch, x0[0], ex[:H8, :7]

        batch, x0, c0 = run(obs["rgb"])
        v = views(obs["rgb"], did)
        dn = [float(_pose_distance(run(r)[2][None], c0[None], W, "euler")[0]) for r in v["noise"]]
        ds = [float(_pose_distance(run(r)[2][None], c0[None], W, "euler")[0]) for r in v["shift"]]
        rng = np.random.default_rng(deterministic_seed(20261130, "epi_resid", did))
        eps = rng.normal(size=(len(TS), *x0.shape)).astype(np.float32)
        res = float(np.mean(np.asarray(f_res(batch, jnp.asarray(x0), jnp.asarray(eps), jnp.asarray(TS)))))
        a = cand["action_exec"][:, :H8, :7].astype(np.float64)
        D = _pose_distance(a[:, None], a[None, :], W, "euler")
        dm = np.delete(D[:, d.medoid_index], d.medoid_index)
        m = np.median(dm)
        mad = np.median(np.abs(dm - m)) + 1e-9
        rows.append(
            {
                "did": did,
                "ep": d.source_episode_id,
                "track": d.track_or_suite,
                "phase": d.strata.get("phase"),
                "decision_index": d.decision_index,
                "q_med": Q[did][d.medoid_index],
                "q_max": max(Q[did].values()),
                "src_success": bool(episodes[d.source_episode_id]["success"]),
                "alea_spread": float(np.median(D[np.triu_indices(len(a), 1)])),
                "alea_outlier": float(((dm - m) / mad > 3).mean()),
                "epi_noise": float(np.mean(dn)),
                "epi_shift": float(np.mean(ds)),
                "flow_resid": res,
                "zero_to_medoid": float(_pose_distance(c0[None], a[d.medoid_index][None], W, "euler")[0]),
            }
        )
        if (i + 1) % 40 == 0:
            print(f"{i + 1}/{len(decs)}", flush=True)
    out = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "outputs/oatu/epistemic_probe.json")
    out.write_text(json.dumps(rows, indent=1))
    report(rows)


def auroc(score, label):
    s, y = np.asarray(score, float), np.asarray(label, bool)
    pos, neg = s[y], s[~y]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float(((pos[:, None] > neg[None]).sum() + 0.5 * (pos[:, None] == neg[None]).sum()) / (len(pos) * len(neg)))


def boot(rows, sig, lab, n=2000, seed=0):
    eps = sorted({r["ep"] for r in rows})
    by = {e: [r for r in rows if r["ep"] == e] for e in eps}
    rng = np.random.default_rng(seed)
    v = []
    for _ in range(n):
        rs = [r for i in rng.integers(0, len(eps), len(eps)) for r in by[eps[i]]]
        v.append(auroc([r[sig] for r in rs], [lab(r) for r in rs]))
    a = auroc([r[sig] for r in rows], [lab(r) for r in rows])
    return f"{a:.2f} [{np.nanpercentile(v, 2.5):.2f}, {np.nanpercentile(v, 97.5):.2f}]"


def report(rows):
    from scipy.stats import spearmanr

    sigs = ["alea_spread", "alea_outlier", "epi_noise", "epi_shift", "flow_resid"]
    T = {
        "FAIL from this state (Q_medoid < 0.5)": lambda r: r["q_med"] < 0.5,
        "source episode FAILS": lambda r: not r["src_success"],
        "OOD track (not T1)": lambda r: not r["track"].startswith("track_1"),
    }
    print(
        f"decisions {len(rows)}; base rates: "
        + ", ".join(f"{k}: {np.mean([f(r) for r in rows]):.2f}" for k, f in T.items())
    )
    print(f"{'signal':13s} " + " | ".join(f"{k:38s}" for k in T) + " | within-task-residual AUROC(fail from state)")
    # control for task difficulty: subtract the per-(track, task) mean of the signal
    key = lambda r: r["ep"].rsplit("/", 1)[0]
    for s in sigs:
        mean = {}
        for r in rows:
            mean.setdefault(key(r), []).append(r[s])
        for r in rows:
            r[s + "_res"] = r[s] - float(np.mean(mean[key(r)]))
        print(
            f"{s:13s} "
            + " | ".join(f"{boot(rows, s, f):38s}" for f in T.values())
            + " | "
            + boot(rows, s + "_res", T["FAIL from this state (Q_medoid < 0.5)"])
        )
    print("Spearman between signals:")
    M = np.array([[spearmanr([r[a] for r in rows], [r[b] for r in rows])[0] for b in sigs] for a in sigs])
    for a, row in zip(sigs, M):
        print(f"  {a:13s} " + " ".join(f"{x:+.2f}" for x in row))
    print("medians: " + ", ".join(f"{s} {np.median([r[s] for r in rows]):.4g}" for s in sigs + ["zero_to_medoid"]))


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[2] == "--report":
        report(json.loads(Path(sys.argv[1]).read_text()))
    else:
        main()
