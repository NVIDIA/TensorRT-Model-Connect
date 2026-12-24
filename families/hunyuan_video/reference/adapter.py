# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native Diffusers HunyuanVideoPipeline adapter for FastHunyuan,
matching families/hunyuan_video/tests/test_e2e.py."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np

LATENT_SHAPE = (1, 16, 2, 8, 8)
HEIGHT = 64
WIDTH = 64
NUM_FRAMES = 5
MAX_SEQUENCE_LENGTH = 16


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        import torch
        from diffusers import HunyuanVideoPipeline

        self.spec, self.host, self.torch = spec, host, torch
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        pipe = HunyuanVideoPipeline.from_pretrained(
            spec.model,
            torch_dtype=spec.dtype,
            **spec.pretrained_kwargs(),
        ).to(spec.device)
        pipe.set_progress_bar_config(disable=True)
        host.maybe_compile(pipe.transformer, spec)
        self.pipe = pipe

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        torch = self.torch
        from torch.nn.attention import SDPBackend, sdpa_kernel

        prompt = str(self.host.required(request, "prompt"))
        height = int(request.get("height") or HEIGHT)
        width = int(request.get("width") or WIDTH)
        num_frames = int(request.get("num_frames") or NUM_FRAMES)
        steps = int(request.get("num_steps") or 2)
        guidance = float(request.get("guidance_scale", 6.0))
        seed = max(int(request.get("seed", 0)), 0)
        if (height, width, num_frames) != (HEIGHT, WIDTH, NUM_FRAMES):
            raise self.host.Error(
                f"FastHunyuan supports only {NUM_FRAMES}x{HEIGHT}x{WIDTH} video generation"
            )
        latents_path = request.get("initial_latents_path")
        if latents_path:
            raw = np.frombuffer(self.host.load_bytes(str(latents_path)), dtype="<f4").copy()
            expected = int(np.prod(LATENT_SHAPE))
            if raw.size != expected:
                raise self.host.Error(
                    f"FastHunyuan latents hold {raw.size} floats; expected {expected}"
                )
            initial = raw.reshape(LATENT_SHAPE)
        else:
            initial = np.random.default_rng(seed).standard_normal(LATENT_SHAPE).astype(np.float32)

        def run() -> np.ndarray:
            latents = torch.from_numpy(initial).to(device=self.spec.device, dtype=self.spec.dtype)
            with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
                output = self.pipe(
                    prompt=prompt,
                    height=height,
                    width=width,
                    num_frames=num_frames,
                    num_inference_steps=steps,
                    guidance_scale=guidance,
                    max_sequence_length=MAX_SEQUENCE_LENGTH,
                    latents=latents,
                    output_type="np",
                )
            frames = np.asarray(output.frames, dtype=np.float32)[0].copy()
            if frames.shape != (NUM_FRAMES, HEIGHT, WIDTH, 3) or not np.isfinite(frames).all():
                raise self.host.Error(
                    f"FastHunyuan reference returned invalid frames: {frames.shape}"
                )
            return np.clip(frames, 0.0, 1.0)

        frames, model_ms = self.host.timed(run)
        return self.host.invocation(
            {
                **self.host.tensor_observation(frames, artifact_base),
                "media_type": "video",
                "num_frames": int(frames.shape[0]),
                "height": int(frames.shape[1]),
                "width": int(frames.shape[2]),
            },
            model_ms,
        )
