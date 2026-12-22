"""E1 (docs/archive/PLAN_2026-11-30.md): frozen pi0.5 prefix embeddings + aleatoric spread for every decision that has a stored
observation under outputs/oatu/{e1/pilot, opc_confirm, random8_r1}. GPU only.
XLA_FLAGS=--xla_gpu_autotune_level=0 .venv-openpi/bin/python analysis/epistemic_embed.py [out.npz]

Per decision: z_mean (2048,) mean of the final PaliGemma hidden states over the valid prefix tokens (3 images + prompt +
state), z_last (2048,) hidden state of the last valid prefix token, spread = median pairwise ccs distance of the 20 stored
samples (first 8 steps), plus ids / track / task / episode / decision index."""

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
from flowbased_aac.oatu.labels import collect_dirs, read_decisions
from flowbased_aac.oatu.records import file_key
from flowbased_aac.vlabench.serve import DEFAULT_CKPT, load_base_policy

W = VARIANTS["medoid"].rot_weight


def embed(self, observation):
    observation = _model.preprocess_observation(None, observation, train=False)
    pt, pm, pa = self.embed_prefix(observation)
    (out, _), _ = self.PaliGemma.llm([pt, None], mask=_pi0.make_attn_mask(pm, pa), positions=jnp.cumsum(pm, axis=1) - 1)
    m = pm[0].astype(jnp.float32)
    h = out[0].astype(jnp.float32)
    last = jnp.argmax(jnp.cumsum(pm[0].astype(jnp.int32)))  # index of the last valid token
    return jnp.sum(h * m[:, None], axis=0) / jnp.sum(m), h[last]


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "outputs/oatu/epistemic_emb.npz")
    items = []
    for root in ("e1/pilot", "opc_confirm", "random8_r1"):
        for c in collect_dirs(ROOT / "outputs/oatu" / root):
            have = {f.stem for f in (c / "observations").glob("*.npz") if not f.name.startswith(".")}
            for did, d in read_decisions(c).items():
                if file_key(did) in have:
                    items.append((root, c, did, d))
    print("decisions with observations:", len(items), flush=True)
    policy = load_base_policy(DEFAULT_CKPT, 0)
    f = nnx_utils.module_jit(types.MethodType(embed, policy._model))
    Z, L, meta, spread = [], [], [], []
    for i, (root, c, did, d) in enumerate(items):
        obs = np.load(c / "observations" / f"{file_key(did)}.npz")
        rgb = obs["rgb"]
        req = {
            "observation/image": rgb[1],
            "observation/second_image": rgb[0],
            "observation/wrist_image": rgb[2],
            "observation/state": obs["state"],
            "prompt": str(obs["instruction"]),
        }
        inputs = policy._input_transform(jax.tree.map(lambda x: x, req))
        zm, zl = f(_model.Observation.from_dict(jax.tree.map(lambda x: jnp.asarray(x)[None], inputs)))
        Z.append(np.asarray(zm, np.float32))
        L.append(np.asarray(zl, np.float32))
        a = np.load(c / f"candidates/{Path(d.simulator_snapshot_ref).stem}.npz")["action_exec"][:, :8, :7].astype(
            np.float64
        )
        D = _pose_distance(a[:, None], a[None, :], W, "euler")
        spread.append(float(np.median(D[np.triu_indices(len(a), 1)])))
        meta.append((root, did, d.source_episode_id, d.track_or_suite, d.task_id, d.decision_index, d.medoid_index))
        if (i + 1) % 500 == 0:
            print(i + 1, flush=True)
    Z, L = np.stack(Z), np.stack(L)
    assert np.isfinite(Z).all() and np.isfinite(L).all()
    np.savez_compressed(
        out,
        z_mean=Z,
        z_last=L,
        spread=np.array(spread),
        root=np.array([m[0] for m in meta]),
        did=np.array([m[1] for m in meta]),
        ep=np.array([m[2] for m in meta]),
        track=np.array([m[3] for m in meta]),
        task=np.array([m[4] for m in meta]),
        decision_index=np.array([m[5] for m in meta]),
        medoid=np.array([m[6] for m in meta]),
    )
    print("saved", out, Z.shape)


if __name__ == "__main__":
    main()
