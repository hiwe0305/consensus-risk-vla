#!/usr/bin/env python3
"""Multi-sample pi0.5 server with scaled initial flow noise (cold sampling, docs/OUTLIER_REJECTION_idea.md) for the
LIBERO / LIBERO-PRO track. Same checkpoint, sampler and key stream as ``aac.py serve-pi05`` (serve_pi05_multisample.py);
the only change is noise = scale * normal(...). Metadata carries ``noise_scale`` so the client can verify it.

    .venv-openpi/bin/python flowbased_aac/serve_pi05_cold.py --noise-scale 0.5 --port 8017
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for _p in (
    ROOT / "flowbased_aac",
    ROOT / "adaptive_action_chunking" / "tools",
    ROOT / "external" / "openpi" / "src",
    ROOT / "external" / "openpi" / "packages" / "openpi-client" / "src",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8017)
    ap.add_argument("--config", default="pi05_libero")
    ap.add_argument(
        "--checkpoint_dir",
        default=str(ROOT / "checkpoints" / "openpi" / "openpi-assets" / "checkpoints" / "pi05_libero"),
    )
    ap.add_argument("--n_samples", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--noise-scale", type=float, required=True)
    args = ap.parse_args(argv)

    from openpi.policies import policy_config
    from openpi.serving import websocket_policy_server
    from openpi.training import config as _config

    from flowbased_aac.vlabench import cold

    ckpt = Path(args.checkpoint_dir).resolve()
    if not ckpt.exists():
        raise FileNotFoundError(f"checkpoint not found: {ckpt}")
    base = policy_config.create_trained_policy(_config.get_config(args.config), str(ckpt))
    policy = cold.build(base, args.n_samples, args.seed, args.noise_scale)
    print(
        f"[serve_pi05_cold] {args.config} N={args.n_samples} seed={args.seed} noise_scale={args.noise_scale} "
        f"on {args.host}:{args.port}",
        flush=True,
    )
    websocket_policy_server.WebsocketPolicyServer(
        policy=policy, host=args.host, port=args.port, metadata=policy.metadata
    ).serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
