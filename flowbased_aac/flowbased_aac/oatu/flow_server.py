"""Server-side N-sample pi0.5 policy for OATU (.venv-openpi): per-request seed + read-only flow-state capture.

Serves as ``serve.py --mode oatu``. Same shared-prefix sampler as the ``aac`` mode (MultiSamplePi05Policy, unchanged),
with two optional request keys:

  ``oatu/seed`` (int)          sampler key = jax.random.key(seed) for this call only. Without it the policy uses the
                               stateful key exactly like the ``aac`` mode (split per call, seed 0 at start).
  ``oatu/capture_tau`` (float) also return the flow state at doc-convention time tau (noise -> data, x_tau =
                               (1 - tau) eps + tau z_1) and the velocity evaluated at that same state and time.

Flow-time convention (verified in external/openpi/src/openpi/models/pi0.py, compute_loss / sample_actions):
openpi uses t = 1 noise, t = 0 data, x_t = t eps + (1 - t) a, target u_t = eps - a, Euler steps dt = -1/num_steps
from t = 1. Hence tau = 1 - t and v_doc = z_1 - eps = -v_openpi. The Euler iterate after k steps sits exactly at
t = 1 - k/num_steps, so tau must be a multiple of 1/num_steps: the captured x_tau is the actual ODE iterate and v_tau
is the network output at (x_tau, t) used for the next step. Nothing is interpolated (doc Algorithm 0, test 4).
mu_tau = x_tau + (1 - tau) v_doc = x_t - t v_openpi (posterior-mean estimate, doc eq. 3.3).

Capture uses a separately jitted copy of the sampler loop that carries the captured tensors; without capture the
unchanged ``aac`` sampler runs. E0 compares the two (``oatu.e0_checks server-parity``).
Response extras: ``oatu/seed_used`` (or -1 = stateful key), ``oatu/noise`` (N, H, 32) initial noise,
``oatu/x_tau`` / ``oatu/v_tau`` / ``oatu/mu_tau`` (N, H, 32, normalized model space, doc convention),
``oatu/capture_t_openpi`` (time value of the carry at capture), ``oatu/capture_step``.
"""

from __future__ import annotations

import time
import types
from typing import Any, Dict

import numpy as np

SEED_KEY, TAU_KEY = "oatu/seed", "oatu/capture_tau"


def capture_step_for_tau(tau: float, num_steps: int) -> int:
    if not 0.0 < tau < 1.0:
        raise ValueError(f"capture tau must be in (0, 1), got {tau}")
    k = tau * num_steps
    if abs(k - round(k)) > 1e-6:
        raise ValueError(f"tau={tau} is not on the Euler grid of {num_steps} steps (multiple of {1 / num_steps})")
    return int(round(k))


def make_capturing_sampler(n: int, capture_step: int):
    """Copy of serve_pi05_multisample.make_shared_prefix_sampler whose loop also carries (x, v, t) at ``capture_step``.

    Returns (x_0, noise, x_cap, v_cap_openpi, t_cap)."""

    import jax
    import jax.numpy as jnp
    from openpi.models import model as _model
    from openpi.models import pi0 as _pi0

    def sample_actions(self, rng, observation, *, num_steps=10):
        observation = _model.preprocess_observation(None, observation, train=False)
        dt = -1.0 / num_steps
        noise = jax.random.normal(rng, (n, self.action_horizon, self.action_dim))

        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
        prefix_attn_mask = _pi0.make_attn_mask(prefix_mask, prefix_ar_mask)
        positions = jnp.cumsum(prefix_mask, axis=1) - 1
        _, kv_cache = self.PaliGemma.llm([prefix_tokens, None], mask=prefix_attn_mask, positions=positions)
        kv_cache = jax.tree.map(lambda x: jnp.broadcast_to(x, (x.shape[0], n, *x.shape[2:])), kv_cache)
        prefix_mask = jnp.broadcast_to(prefix_mask, (n, prefix_mask.shape[1]))
        observation = jax.tree.map(lambda x: jnp.broadcast_to(x, (n, *x.shape[1:])), observation)

        def step(carry):
            x_t, time_, k, x_cap, v_cap, t_cap = carry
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
            hit = k == capture_step
            x_cap = jnp.where(hit, x_t, x_cap)
            v_cap = jnp.where(hit, v_t, v_cap)
            t_cap = jnp.where(hit, time_, t_cap)
            return x_t + dt * v_t, time_ + dt, k + 1, x_cap, v_cap, t_cap

        zeros = jnp.zeros_like(noise)
        init = (noise, 1.0, jnp.int32(0), zeros, zeros, jnp.float32(jnp.nan))
        x_0, _, _, x_cap, v_cap, t_cap = jax.lax.while_loop(lambda c: c[1] >= -dt / 2, step, init)
        return x_0, noise, x_cap, v_cap, t_cap

    return sample_actions


class OatuMultiSamplePolicy:
    """MultiSamplePi05Policy (aac mode) + per-request seed + optional flow capture. Default path == aac mode."""

    def __init__(self, policy, n_samples: int = 20, seed: int = 0):
        import jax
        from openpi.shared import nnx_utils
        from serve_pi05_multisample import MultiSamplePi05Policy

        self._base = MultiSamplePi05Policy(policy, n_samples, seed, seed_per_step=False)
        self._policy, self._n, self._seed = policy, int(n_samples), int(seed)
        self._num_steps = int(policy._sample_kwargs.get("num_steps", 10))
        self._capture_samplers: Dict[int, Any] = {}
        self._nnx_utils, self._jax = nnx_utils, jax

    @property
    def metadata(self) -> Dict[str, Any]:
        meta = dict(self._base.metadata)
        meta.update(
            {
                "oatu": True,
                "num_flow_steps": self._num_steps,
                "flow_time_convention_returned": "noise_to_data",
                "openpi_flow_time": "t=1 noise -> t=0 data (tau = 1 - t, v_doc = -v_openpi)",
            }
        )
        return meta

    def _capture_sampler(self, step: int):
        if step not in self._capture_samplers:
            fn = make_capturing_sampler(self._n, step)
            self._capture_samplers[step] = self._nnx_utils.module_jit(types.MethodType(fn, self._policy._model))
        return self._capture_samplers[step]

    def infer(self, obs: dict) -> dict:
        import jax
        import jax.numpy as jnp
        from openpi.models import model as _model

        obs = dict(obs)
        seed = obs.pop(SEED_KEY, None)
        tau = obs.pop(TAU_KEY, None)
        b = self._base
        p = self._policy
        inputs = p._input_transform(jax.tree.map(lambda x: x, obs))
        state = np.asarray(inputs["state"])
        if seed is None:  # stateful key, identical to the aac mode
            b._rng, sample_rng = jax.random.split(b._rng)
            seed_used = -1
        else:
            seed_used = int(seed)
            sample_rng = jax.random.key(seed_used)

        start = time.monotonic()
        batch = _model.Observation.from_dict(jax.tree.map(lambda x: jnp.asarray(x)[None], inputs))
        extra: Dict[str, Any] = {"oatu/seed_used": seed_used}
        if tau is None:
            actions = np.asarray(jax.block_until_ready(b._sample(sample_rng, batch, **p._sample_kwargs)))
            extra["oatu/noise"] = np.asarray(jax.random.normal(sample_rng, actions.shape))
        else:
            tau = float(tau)
            k = capture_step_for_tau(tau, self._num_steps)
            out = jax.block_until_ready(self._capture_sampler(k)(sample_rng, batch, **p._sample_kwargs))
            actions, noise, x_cap, v_cap_openpi, t_cap = (np.asarray(o) for o in out)
            t_cap = float(t_cap)
            if not abs(t_cap - (1.0 - tau)) < 1e-4:
                raise RuntimeError(f"captured at openpi t={t_cap}, expected {1.0 - tau} (flow-time mapping broken)")
            v_doc = -v_cap_openpi
            extra.update(
                {
                    "oatu/noise": noise,
                    "oatu/x_tau": x_cap,
                    "oatu/v_tau": v_doc,
                    "oatu/mu_tau": x_cap + (1.0 - tau) * v_doc,
                    "oatu/capture_t_openpi": t_cap,
                    "oatu/capture_step": k,
                    "oatu/capture_tau": tau,
                }
            )
        infer_ms = (time.monotonic() - start) * 1000.0
        per_sample = [p._output_transform({"state": state, "actions": actions[i]})["actions"] for i in range(self._n)]
        out = {"actions": np.stack(per_sample), "normalized_action": actions, "policy_timing": {"infer_ms": infer_ms}}
        out.update(extra)
        return out


def selfcheck(request_path: str, n: int, taus, checkpoint: str | None = None) -> dict:
    """In-process E0 check (no websocket; works on CPU): stateful path == aac mode bit for bit, seeded determinism,
    capture ON vs OFF, capture time. ``request_path``: npz from ``e0_checks.py dump-request``."""

    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[3]
    for p in (
        root / "adaptive_action_chunking" / "tools",
        root / "flowbased_aac",
        root / "external" / "openpi" / "src",
    ):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    from serve_pi05_multisample import MultiSamplePi05Policy

    from flowbased_aac.vlabench.serve import DEFAULT_CKPT, load_base_policy

    d = np.load(request_path, allow_pickle=False)
    req = {
        k: d[k]
        for k in ("observation/image", "observation/second_image", "observation/wrist_image", "observation/state")
    }
    req["prompt"] = str(d["prompt"])
    base = load_base_policy(checkpoint or DEFAULT_CKPT, 0)
    aac = MultiSamplePi05Policy(base, n, 0, seed_per_step=False)
    oatu = OatuMultiSamplePolicy(base, n, 0)
    res: dict = {"n": n}
    a1, o1 = aac.infer(dict(req)), oatu.infer(dict(req))  # both fresh: first split of key(0)
    res["stateful_equals_aac_bitwise"] = bool(np.array_equal(a1["normalized_action"], o1["normalized_action"]))
    s1 = oatu.infer({**req, SEED_KEY: 7})
    s2 = oatu.infer({**req, SEED_KEY: 7})
    res["seeded_deterministic"] = bool(np.array_equal(s1["normalized_action"], s2["normalized_action"]))
    res["noise_shape_ok"] = s1["oatu/noise"].shape == s1["normalized_action"].shape
    for tau in taus:
        c = oatu.infer({**req, SEED_KEY: 7, TAU_KEY: tau})
        res[f"tau{tau}"] = {
            "max_abs_diff_normalized": float(np.abs(c["normalized_action"] - s1["normalized_action"]).max()),
            "max_abs_diff_actions": float(np.abs(c["actions"] - s1["actions"]).max()),
            "noise_equal": bool(np.array_equal(c["oatu/noise"], s1["oatu/noise"])),
            "capture_t_openpi": c["oatu/capture_t_openpi"],
            "mu_minus_endpoint_rms": float(np.sqrt(np.mean((c["oatu/mu_tau"] - c["normalized_action"]) ** 2))),
            "x_minus_endpoint_rms": float(np.sqrt(np.mean((c["oatu/x_tau"] - c["normalized_action"]) ** 2))),
        }
    return res


if __name__ == "__main__":
    import argparse
    import json

    ap = argparse.ArgumentParser(description="OATU flow-server self-check (in-process, .venv-openpi)")
    ap.add_argument("--request", required=True)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--taus", default="0.5")
    ap.add_argument("--report", default=None)
    a = ap.parse_args()
    out = selfcheck(a.request, a.n, [float(x) for x in a.taus.split(",")])
    text = json.dumps(out, indent=2)
    print(text)
    if a.report:
        open(a.report, "w").write(text + "\n")
