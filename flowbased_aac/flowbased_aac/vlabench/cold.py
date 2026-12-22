"""Cold sampling for the pi0.5 multi-sample server (docs/OUTLIER_REJECTION_idea.md).

``ScaledNoiseMultiSamplePolicy`` is ``MultiSamplePi05Policy`` (the AAC server, untouched) whose initial flow noise is
multiplied by ``noise_scale``: x_1 = s * eps, eps ~ N(0, I) drawn from the same key stream. s = 1 is bit-identical to the
aac mode (checked by ``.venv-openpi/bin/python flowbased_aac/flowbased_aac/vlabench/cold.py --check``), s = 0 is one deterministic chunk per observation.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for _p in (ROOT / "flowbased_aac", ROOT / "adaptive_action_chunking" / "tools", ROOT / "external" / "openpi" / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def make_scaled_noise_sampler(n: int, scale: float):
    """serve_pi05_multisample.make_shared_prefix_sampler with ``noise = scale * normal(rng, ...)`` (nothing else changed)."""

    import jax
    import jax.numpy as jnp
    from openpi.models import model as _model
    from openpi.models import pi0 as _pi0

    def sample_actions(self, rng, observation, *, num_steps=10):
        observation = _model.preprocess_observation(None, observation, train=False)
        dt = -1.0 / num_steps
        noise = scale * jax.random.normal(rng, (n, self.action_horizon, self.action_dim))

        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
        prefix_attn_mask = _pi0.make_attn_mask(prefix_mask, prefix_ar_mask)
        positions = jnp.cumsum(prefix_mask, axis=1) - 1
        _, kv_cache = self.PaliGemma.llm([prefix_tokens, None], mask=prefix_attn_mask, positions=positions)
        kv_cache = jax.tree.map(lambda x: jnp.broadcast_to(x, (x.shape[0], n, *x.shape[2:])), kv_cache)
        prefix_mask = jnp.broadcast_to(prefix_mask, (n, prefix_mask.shape[1]))
        observation = jax.tree.map(lambda x: jnp.broadcast_to(x, (n, *x.shape[1:])), observation)

        def step(carry):
            x_t, time_ = carry
            suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(
                observation, x_t, jnp.broadcast_to(time_, n)
            )
            suffix_attn_mask = _pi0.make_attn_mask(suffix_mask, suffix_ar_mask)
            prefix_attn = jnp.broadcast_to(prefix_mask[:, None, :], (n, suffix_tokens.shape[1], prefix_mask.shape[1]))
            full_attn_mask = jnp.concatenate([prefix_attn, suffix_attn_mask], axis=-1)
            pos = jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1
            (_, suffix_out), _ = self.PaliGemma.llm(
                [None, suffix_tokens],
                mask=full_attn_mask,
                positions=pos,
                kv_cache=kv_cache,
                adarms_cond=[None, adarms_cond],
            )
            v_t = self.action_out_proj(suffix_out[:, -self.action_horizon :])
            return x_t + dt * v_t, time_ + dt

        x_0, _ = jax.lax.while_loop(lambda c: c[1] >= -dt / 2, step, (noise, 1.0))
        return x_0

    return sample_actions


def build(policy, n_samples: int, seed: int, noise_scale: float):
    from openpi.shared import nnx_utils
    from serve_pi05_multisample import MultiSamplePi05Policy

    class ScaledNoiseMultiSamplePolicy(MultiSamplePi05Policy):
        def __init__(self):
            super().__init__(policy, n_samples, seed, seed_per_step=False)
            self._noise_scale = float(noise_scale)
            self._sample = nnx_utils.module_jit(
                types.MethodType(make_scaled_noise_sampler(self._n, self._noise_scale), policy._model)
            )

        @property
        def metadata(self):
            meta = dict(super().metadata)
            meta["noise_scale"] = self._noise_scale
            return meta

    return ScaledNoiseMultiSamplePolicy()


def _check() -> int:
    """GPU: on one stored observation, s = 1 must equal the aac-mode sampler bit for bit; s = 0 must give n identical
    chunks; s = 0.5 must differ from s = 1. Run with XLA_FLAGS=--xla_gpu_autotune_level=0."""

    import glob

    import numpy as np

    from flowbased_aac.vlabench.serve import DEFAULT_CKPT, load_base_policy
    from serve_pi05_multisample import MultiSamplePi05Policy

    f = sorted(glob.glob(str(ROOT / "outputs/oatu/e1/pilot/collect_T1/observations/*.npz")))[0]
    obs = np.load(f)
    rgb = obs["rgb"]
    req = {
        "observation/image": rgb[1],
        "observation/second_image": rgb[0],
        "observation/wrist_image": rgb[2],
        "observation/state": obs["state"],
        "prompt": str(obs["instruction"]),
    }
    base = load_base_policy(DEFAULT_CKPT, 0)
    ref = MultiSamplePi05Policy(base, 20, 0, seed_per_step=False).infer(dict(req))
    out = {s: build(base, 20, 0, s).infer(dict(req)) for s in (1.0, 0.5, 0.0)}  # same seed -> same first key
    a1, a5, a0 = (np.asarray(out[s]["actions"]) for s in (1.0, 0.5, 0.0))
    res = {
        "s1_equals_aac_mode": bool(np.array_equal(a1, np.asarray(ref["actions"]))),
        "s1_max_abs_diff": float(np.abs(a1 - np.asarray(ref["actions"])).max()),
        "s0_all_samples_identical": bool(np.abs(a0 - a0[:1]).max() == 0.0),
        "s05_differs_from_s1": bool(np.abs(a5 - a1).max() > 1e-4),
        "spread_mm": {
            str(s): float(
                1000
                * np.linalg.norm(
                    np.asarray(out[s]["actions"])[:, :8, :3] - np.asarray(out[s]["actions"])[:, :8, :3].mean(0), axis=-1
                ).mean()
            )
            for s in (1.0, 0.5, 0.0)
        },
    }
    print(res)
    return int(not (res["s1_equals_aac_mode"] and res["s0_all_samples_identical"] and res["s05_differs_from_s1"]))


if __name__ == "__main__":
    sys.exit(_check() if "--check" in sys.argv else 0)
