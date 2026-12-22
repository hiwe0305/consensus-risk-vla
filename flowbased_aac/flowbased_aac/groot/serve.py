#!/usr/bin/env python3
"""X2: websocket server for GR00T N1.7 on LIBERO (OpenPI msgpack protocol, the same client as the π0.5 AAC server).

One request = one observation; the response holds N flow samples of the 16-step chunk:
  Request : {"observation/image", "observation/wrist_image": (256, 256, 3) uint8 rotated 180 deg by the client,
             "observation/state": (8,), "prompt": str}
  Response: actions (N, 16, 7) in env units (gripper in {-1, +1}), normalized_action (N, 16, 7) = the model output in
            its min-max space [-1, 1] before unnormalization, policy_timing.infer_ms

The VLM backbone (Cosmos-Reason2-2B / Qwen3-VL) runs once per observation with batch 1; its features are repeated N
times and the action head draws N independent initial noises (torch.randn per batch element, one stateful RNG seeded
once). --self-check compares this against the plain batch-N forward under the same seed and exits.

Offline: the checkpoint and GR00T-N1.7-3B are local directories, and the processor files of the gated
nvidia/Cosmos-Reason2-2B are read from --processor-dir (the identical files of Qwen/Qwen3-VL-2B-Instruct).
"""

from __future__ import annotations

import argparse
import copy
import logging
import os
from pathlib import Path
import sys
import threading
import time
import types

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
for p in (ROOT / "flowbased_aac", ROOT / "external" / "openpi" / "packages" / "openpi-client" / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from flowbased_aac.groot.batching import repeat_batch, request_to_arrays, response  # noqa: E402

CKPTS = ROOT / "checkpoints" / "groot"


class GrootSampler:
    def __init__(self, checkpoint: str, base_model: str, processor_dir: str, device: str = "cuda", seed: int = 0):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        import torch
        from lerobot.policies.groot import processor_groot as pg
        from lerobot.policies.groot.configuration_groot import GrootConfig
        from lerobot.policies.groot.modeling_groot import GrootPolicy

        build = pg._build_n1_7_processor
        pg._build_n1_7_processor = lambda model_name=None: build(processor_dir)  # gated hub id -> local identical files
        self.torch = torch
        cfg = GrootConfig.from_pretrained(checkpoint)
        cfg.base_model_path = base_model
        cfg.device = device
        self.policy = GrootPolicy.from_pretrained(checkpoint, config=cfg).to(device).eval()
        self.pre, self.post = pg.make_groot_pre_post_processors_from_pretrained(
            cfg, checkpoint, preprocessor_overrides={"device_processor": {"device": device}}
        )
        self.chunk = int(cfg.chunk_size)
        self.model = self.policy._groot_model
        self._plain_get_action = self.model.get_action
        self.n = 1
        model = self.model

        def shared_get_action(_self, inputs, options=None):
            """GR00TN17.get_action with the backbone and the state encoder run once (batch 1) and the flow sampler
            (GR00TN17ActionHead.get_action_with_features) run on n copies of exactly what it reads: the VL features,
            the state features, the embodiment id and the two backbone masks. The backbone output also holds
            non-batch tensors (e.g. flattened image embeddings, job 423432), which are not repeated."""
            if options is not None:
                raise ValueError("RTC options are not used by the X2 server")
            backbone_inputs, action_inputs = model.prepare_input(inputs)
            bo = model.backbone(backbone_inputs)
            head = model.action_head
            feats = head._encode_features(bo, action_inputs)
            bo_n = copy.copy(bo)
            for k in ("image_mask", "backbone_attention_mask"):
                if bo_n.get(k) is not None:
                    bo_n[k] = repeat_batch(bo_n[k], self.n)
            return head.get_action_with_features(
                backbone_features=repeat_batch(feats["backbone_features"], self.n),
                state_features=repeat_batch(feats["state_features"], self.n),
                embodiment_id=repeat_batch(action_inputs["embodiment_id"], self.n),
                backbone_output=bo_n,
                action_input={},
                options=None,
            )

        self._shared_get_action = types.MethodType(shared_get_action, model)
        torch.manual_seed(seed)

    def _batch(self, req: dict, n: int) -> dict:
        arr = request_to_arrays(req, n)
        return {k: (v if k == "task" else self.torch.from_numpy(v)) for k, v in arr.items()}

    def sample(self, req: dict, n: int, shared: bool = True) -> dict:
        torch = self.torch
        t0 = time.perf_counter()
        with torch.inference_mode():
            if shared:
                self.n, self.model.get_action = n, self._shared_get_action
                batch = self.pre(self._batch(req, 1))
            else:
                self.model.get_action = self._plain_get_action
                batch = self.pre(self._batch(req, n))
            try:
                raw = self.policy.predict_action_chunk(batch)  # (n, 16, 7), min-max space
            finally:
                self.model.get_action = self._plain_get_action
            normalized = raw.float().clamp(-1.0, 1.0)
            actions = self.post(raw)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return response(actions.float().cpu().numpy(), normalized.cpu().numpy(), 1000 * (time.perf_counter() - t0))


def self_check(s: GrootSampler, n: int) -> int:
    rng = np.random.default_rng(0)
    req = {
        "observation/image": rng.integers(0, 256, (256, 256, 3), dtype=np.uint8),
        "observation/wrist_image": rng.integers(0, 256, (256, 256, 3), dtype=np.uint8),
        "observation/state": np.array([0.0, 0.0, 1.0, 3.1, 0.0, 0.0, 0.04, -0.04]),
        "prompt": "put both the alphabet soup and the tomato sauce in the basket",
    }
    s.sample(req, n)  # warm-up
    s.torch.manual_seed(123)
    a = s.sample(req, n, shared=True)
    s.torch.manual_seed(123)
    b = s.sample(req, n, shared=False)
    d = np.abs(a["normalized_action"] - b["normalized_action"])
    spread = float(a["normalized_action"].std(axis=0).mean())
    print(
        f"[groot self-check] n={n} shapes {a['actions'].shape} {a['normalized_action'].shape} | shared vs batch-N: "
        f"max |diff| {d.max():.4f}, mean {d.mean():.5f} | between-sample std {spread:.4f} | gripper values "
        f"{sorted(set(np.round(a['actions'][..., -1].ravel(), 3)))} | ms shared {a['policy_timing']['infer_ms']:.0f} "
        f"batch {b['policy_timing']['infer_ms']:.0f}",
        flush=True,
    )
    grip_ok = set(np.round(a["actions"][..., -1].ravel(), 3)) <= {-1.0, 1.0}
    same = n == 1 or (spread > 1e-3 and d.mean() < 0.1 * spread)  # n = 1: shared and plain are the same computation
    ok = a["actions"].shape == (n, s.chunk, 7) and grip_ok and same
    print("[groot self-check]", "OK" if ok else "FAILED", flush=True)
    return 0 if ok else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default=str(CKPTS / "gr00t17-lerobot-libero_10-640"))
    ap.add_argument("--base-model", default=str(CKPTS / "GR00T-N1.7-3B"))
    ap.add_argument("--processor-dir", default=str(CKPTS / "cosmos_reason2_processor"))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8015)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-samples", type=int, default=20)
    ap.add_argument("--self-check", action="store_true")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    sampler = GrootSampler(args.checkpoint, args.base_model, args.processor_dir, device=args.device, seed=args.seed)
    if args.self_check:
        return self_check(sampler, args.n_samples)

    from openpi_client import msgpack_numpy
    from websockets.sync.server import serve

    lock = threading.Lock()
    metadata = {
        "mode": "aac",
        "model": "groot_n1_7",
        "chunk_size": sampler.chunk,
        "action_dim": 7,
        "seed": args.seed,
        "n_samples": args.n_samples,
        "noise_scale": 1.0,
        "checkpoint": str(Path(args.checkpoint).resolve()),
    }

    def handler(ws):
        packer = msgpack_numpy.Packer()
        ws.send(packer.pack(metadata))
        while True:
            try:
                msg = ws.recv()
            except Exception:
                return
            try:
                with lock:
                    out = sampler.sample(msgpack_numpy.unpackb(msg), args.n_samples)
                ws.send(packer.pack(out))
            except Exception as exc:
                logging.exception("groot inference failed")
                ws.send(f"Inference error: {type(exc).__name__}")
                raise

    with serve(handler, args.host, args.port, compression=None, max_size=64 * 1024 * 1024) as server:
        print(
            f"[groot serve] n={args.n_samples} chunk={sampler.chunk} on {args.host}:{args.port} server listening",
            flush=True,
        )
        server.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
