"""docs/OUTLIER_REJECTION_idea.md. XLA_FLAGS=--xla_gpu_autotune_level=0 .venv-openpi/bin/python analysis/cold_sampling_probe.py 120
Probe: chunks from scaled initial noise s * eps (same 20 stored eps) -> outlier rate w.r.t. the stored 20-sample set."""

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
from flowbased_aac.ccs import VARIANTS, _pose_distance, select_chunk
from flowbased_aac.oatu.labels import decisions_with_labels
from flowbased_aac.vlabench.serve import DEFAULT_CKPT, load_base_policy


def make_sampler(n):
    def sample(self, observation, noise, *, num_steps=10):
        observation = _model.preprocess_observation(None, observation, train=False)
        dt = -1.0 / num_steps
        pt, pm, pa = self.embed_prefix(observation)
        _, kv = self.PaliGemma.llm([pt, None], mask=_pi0.make_attn_mask(pm, pa), positions=jnp.cumsum(pm, axis=1) - 1)
        kv = jax.tree.map(lambda x: jnp.broadcast_to(x, (x.shape[0], n, *x.shape[2:])), kv)
        pm = jnp.broadcast_to(pm, (n, pm.shape[1]))
        observation = jax.tree.map(lambda x: jnp.broadcast_to(x, (n, *x.shape[1:])), observation)

        def step(carry):
            x_t, t = carry
            st, sm, sa, ad = self.embed_suffix(observation, x_t, jnp.broadcast_to(t, n))
            att = jnp.concatenate(
                [jnp.broadcast_to(pm[:, None, :], (n, st.shape[1], pm.shape[1])), _pi0.make_attn_mask(sm, sa)], axis=-1
            )
            pos = jnp.sum(pm, axis=-1)[:, None] + jnp.cumsum(sm, axis=-1) - 1
            (_, so), _ = self.PaliGemma.llm([None, st], mask=att, positions=pos, kv_cache=kv, adarms_cond=[None, ad])
            return x_t + dt * self.action_out_proj(so[:, -self.action_horizon :]), t + dt

        x0, _ = jax.lax.while_loop(lambda c: c[1] >= -dt / 2, step, (noise, 1.0))
        return x0

    return sample


decs, _, cdir = decisions_with_labels(ROOT / "outputs/oatu/e1/pilot", "pilot")
items = [
    {
        "observation": str(cdir[k] / d.observation_ref),
        "candidates": str(cdir[k] / f"candidates/{Path(d.simulator_snapshot_ref).stem}.npz"),
    }
    for k, d in sorted(decs.items())
]
items = items[:: max(1, len(items) // int(sys.argv[1]))][: int(sys.argv[1])]
policy = load_base_policy(DEFAULT_CKPT, 0)
model = policy._model
fn = nnx_utils.module_jit(types.MethodType(make_sampler(20), model))
W = VARIANTS["medoid"].rot_weight
h = 8
scales = (1.0, 0.9, 0.75, 0.5, 0.25, 0.0)
stat = {s: {"z3": [], "z6": [], "dmed": [], "spread": []} for s in scales}
repro = []
for it in items:
    obs = np.load(it["observation"])
    cand = np.load(it["candidates"])
    rgb = obs["rgb"]
    req = {
        "observation/image": rgb[1],
        "observation/second_image": rgb[0],
        "observation/wrist_image": rgb[2],
        "observation/state": obs["state"],
        "prompt": str(obs["instruction"]),
    }
    inputs = policy._input_transform(jax.tree.map(lambda x: x, req))
    state = np.asarray(inputs["state"])
    batch = _model.Observation.from_dict(jax.tree.map(lambda x: jnp.asarray(x)[None], inputs))
    ref = cand["action_exec"]
    a = ref[:, :h]
    med = int(select_chunk(ref, h, None, 0, VARIANTS["medoid"]).index)
    dm = _pose_distance(a, a[med][None], W, "euler")
    oth = np.delete(dm, med)
    m = np.median(oth)
    mad = np.median(np.abs(oth - m)) + 1e-9
    for s in scales:
        x0 = np.asarray(fn(batch, jnp.asarray(cand["noise"], jnp.float32) * s))
        ex = np.stack(
            [policy._output_transform({"state": state, "actions": x0[i]})["actions"] for i in range(20)]
        ).astype(np.float64)
        if s == 1.0:
            repro.append(float(np.abs(ex[..., :7] - ref[..., :7]).max()))
        d = _pose_distance(ex[:, :h, :7], a[med][None], W, "euler")
        z = (d - m) / mad
        stat[s]["z3"].append((z > 3).mean())
        stat[s]["z6"].append((z > 6).mean())
        stat[s]["dmed"].append(np.median(d))
        stat[s]["spread"].append(np.median(_pose_distance(ex[:, None, :h, :7], ex[None, :, :h, :7], W, "euler")))
print("decisions", len(items), "| s=1 reproduces stored chunks: max abs diff", max(repro))
print("scale  P(z>3)  P(z>6)  median dist to stored medoid (mm)  median pairwise spread (mm)")
for s in scales:
    t = stat[s]
    print(
        f"{s:4.2f}   {np.mean(t['z3']):.3f}   {np.mean(t['z6']):.3f}   {np.mean(t['dmed']) * 1000:6.1f}   {np.mean(t['spread']) * 1000:6.1f}"
    )
