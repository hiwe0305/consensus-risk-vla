#!/usr/bin/env python3
"""OpenPI websocket server for VLABench/pi05-primitive-10task (JAX, .venv-openpi), with the O-LONG samplers.

  --mode vanilla : plain OpenPI ``Policy.infer`` (the official serving path of the checkpoint), one chunk per call.
  --mode duac    : ``flowbased_aac.duac_policy.DuacPolicy`` (same JAX sampler as the LIBERO track): one chunk plus
                   the DUAC profile U (eq. 6, tau = 0.9, K = 40 Hutchinson probes on the 7 real action dims).
                   Also serves the Fixed-k and Random-h arms so DUAC's proposal is always logged.
  --mode aac     : ``MultiSamplePi05Policy`` from adaptive_action_chunking/tools/serve_pi05_multisample.py:
                   N = 20 chunks sharing one prefix encoding (AAC backbone).
  --mode oatu    : the aac sampler + optional per-request seed (``oatu/seed``) and read-only capture of the flow state
                   at tau (``oatu/capture_tau``); without these keys it behaves exactly like --mode aac
                   (flowbased_aac/oatu/flow_server.py, OATU E0/E1).

Request : the official client keys (``observation/image``, ``observation/second_image``, ``observation/wrist_image``,
          ``observation/state`` (7,), ``prompt``); images at native 480x480, resized with padding to 224 by the model
          transforms, exactly as in the official pipeline.
Response: actions (H, 7) or (N, H, 7) ABSOLUTE targets (AbsoluteActions adds the state back), normalized_action
          (model space, delta w.r.t. the state), DUAC: u_step / duac_divergence / duac_horizon;
          policy_timing: infer_ms (model only, block_until_ready), server_ms (incl. input/output transforms),
          peak_gpu_mb (JAX allocator peak since start).
The RNG is the policy's single stateful JAX key (seed 0), as in the O-LONG protocol.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import tempfile
import time

if "XDG_CACHE_HOME" not in os.environ:
    _cache = Path.home() / ".cache" / "duac"
    try:
        _cache.mkdir(parents=True, exist_ok=True)
        os.environ["XDG_CACHE_HOME"] = str(_cache)
    except OSError:
        os.environ["XDG_CACHE_HOME"] = tempfile.mkdtemp(prefix="duac_")

ROOT = Path(__file__).resolve().parents[3]
for _p in (
    ROOT / "flowbased_aac",
    ROOT / "adaptive_action_chunking" / "tools",
    ROOT / "external" / "openpi" / "src",
    ROOT / "external" / "openpi" / "packages" / "openpi-client" / "src",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

DEFAULT_CKPT = ROOT / "checkpoints" / "vlabench" / "pi05-primitive-10task"
DEFAULT_CKPTS = {"pi05": DEFAULT_CKPT, "pi0": ROOT / "checkpoints" / "vlabench" / "pi0-primitive-10task"}  # X1: pi0


def peak_gpu_mb() -> float:
    import jax

    try:
        stats = jax.devices()[0].memory_stats() or {}
        return round(stats.get("peak_bytes_in_use", 0) / 2**20, 1)
    except Exception:  # CPU backend
        return 0.0


def _device_kind() -> str:
    import jax

    try:
        return str(jax.devices()[0].device_kind)
    except Exception:
        return "?"


def load_base_policy(checkpoint: str | Path, seed: int = 0, model: str = "pi05"):
    import jax
    from openpi.policies import policy_config as _policy_config

    from flowbased_aac.vlabench.openpi_config import get_train_config

    ckpt = Path(checkpoint).resolve()
    if not (ckpt / "params").exists():
        raise FileNotFoundError(f"{ckpt}/params not found (see docs/VLABENCH_INTEGRATION.md for the download)")
    base = _policy_config.create_trained_policy(get_train_config(model), str(ckpt))
    base._rng = jax.random.key(seed)  # Policy's stateful key (OpenPI default key(0))
    return base


class TimedPolicy:
    """Adds server-side wall time and the GPU peak to any OpenPI-style policy's response."""

    def __init__(self, policy, mode: str, extra_metadata: dict):
        self._policy, self._mode, self._extra = policy, mode, extra_metadata

    @property
    def metadata(self):
        meta = dict(self._policy.metadata)
        meta.update(self._extra)
        return meta

    def infer(self, obs: dict) -> dict:
        started = time.perf_counter()
        out = dict(self._policy.infer(obs))
        timing = dict(out.get("policy_timing") or {})
        timing["server_ms"] = 1000.0 * (time.perf_counter() - started)
        timing["peak_gpu_mb"] = peak_gpu_mb()
        out["policy_timing"] = timing
        out["server_mode"] = self._mode
        return out


def build_policy(
    mode: str,
    checkpoint,
    *,
    seed: int = 0,
    tau: float = 0.9,
    num_probes: int = 40,
    n_samples: int = 20,
    noise_scale: float = 1.0,
    model: str = "pi05",
):
    base = load_base_policy(checkpoint, seed, model)
    meta = {
        "benchmark": "vlabench",
        "mode": mode,
        "model": model,
        "checkpoint": str(Path(checkpoint).resolve()),
        "seed": seed,
        "action_horizon": int(base._model.action_horizon),
        "action_dim": 7,
        "device": _device_kind(),
    }
    if mode == "vanilla":
        return TimedPolicy(base, mode, meta)
    if mode == "duac":
        from flowbased_aac.duac_policy import DUACConfig, DuacPolicy

        cfg = DUACConfig(
            chunk_horizon=int(base._model.action_horizon), tau=tau, num_probes=num_probes, valid_action_dim=7
        )
        meta.update(tau=tau, num_probes=num_probes)
        return TimedPolicy(DuacPolicy(base, cfg, seed=seed, seed_per_step=False), mode, meta)
    if mode == "aac":
        from serve_pi05_multisample import MultiSamplePi05Policy

        meta.update(n_samples=n_samples, noise_scale=float(noise_scale))
        if noise_scale != 1.0:  # cold sampling (docs/OUTLIER_REJECTION_idea.md): initial flow noise x noise_scale
            from flowbased_aac.vlabench import cold

            return TimedPolicy(cold.build(base, n_samples, seed, noise_scale), mode, meta)
        return TimedPolicy(MultiSamplePi05Policy(base, n_samples, seed, seed_per_step=False), mode, meta)
    if mode == "oatu":
        from flowbased_aac.oatu.flow_server import OatuMultiSamplePolicy

        meta.update(n_samples=n_samples)
        return TimedPolicy(OatuMultiSamplePolicy(base, n_samples, seed), mode, meta)
    raise ValueError(f"unknown mode {mode!r}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["vanilla", "duac", "aac", "oatu"], required=True)
    ap.add_argument(
        "--model",
        choices=sorted(DEFAULT_CKPTS),
        default="pi05",
        help="pi05 (VLABench/pi05-primitive-10task) or pi0 (VLABench/pi0-primitive-10task, experiment X1)",
    )
    ap.add_argument("--checkpoint", default=None, help="default: checkpoints/vlabench/<model>-primitive-10task")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8700)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tau", type=float, default=0.9)
    ap.add_argument("--num-probes", type=int, default=40)
    ap.add_argument("--n-samples", type=int, default=20)
    ap.add_argument(
        "--noise-scale",
        type=float,
        default=1.0,
        help="aac mode only: multiply the initial flow noise by this factor (1 = unchanged, 0 = deterministic)",
    )
    ap.add_argument("--no-warmup", action="store_true", help="skip the 2 warm-up calls before serving")
    args = ap.parse_args(argv)
    if args.noise_scale != 1.0 and args.mode != "aac":
        ap.error("--noise-scale needs --mode aac")

    from openpi.serving import websocket_policy_server

    policy = build_policy(
        args.mode,
        args.checkpoint or DEFAULT_CKPTS[args.model],
        seed=args.seed,
        tau=args.tau,
        num_probes=args.num_probes,
        n_samples=args.n_samples,
        noise_scale=args.noise_scale,
        model=args.model,
    )
    if not args.no_warmup:
        # JIT-compile before any client connects: the first call blocks the server's event loop for the whole compile
        # (tens of seconds on an L40S), longer than the websockets keepalive (ping 20 s + timeout 20 s), so clients
        # waiting on a cold server were dropped with "1011 keepalive ping timeout". Shapes as policy_request sends them.
        import numpy as np

        t0 = time.perf_counter()
        img = np.zeros((480, 480, 3), np.uint8)
        for _ in range(2):  # 2nd call: confirms no recompile (it should take the steady-state time)
            policy.infer(
                {
                    "observation/image": img,
                    "observation/second_image": img,
                    "observation/wrist_image": img,
                    "observation/state": np.zeros(7),
                    "prompt": "pick up the toy",
                }
            )
            print(f"[vlabench serve] warm-up call done at {time.perf_counter() - t0:.1f} s", flush=True)
    print(
        f"[vlabench serve] model={args.model} mode={args.mode} noise_scale={args.noise_scale} on {args.host}:{args.port} server listening",
        flush=True,
    )
    websocket_policy_server.WebsocketPolicyServer(
        policy=policy, host=args.host, port=args.port, metadata=policy.metadata
    ).serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
