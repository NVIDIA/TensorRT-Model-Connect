# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native Diffusers HunyuanDiTPipeline adapter with matched Box-Muller DDPM step noise."""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Any, Mapping
from unittest.mock import patch

import numpy as np

from families.hunyuandit.tests.reference import LATENT_SHAPE, noise

_RNG_PATCH_LOCK = threading.Lock()


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        import torch
        from diffusers import HunyuanDiTPipeline

        self.spec, self.host, self.torch = spec, host, torch
        pipe = HunyuanDiTPipeline.from_pretrained(
            spec.model,
            torch_dtype=spec.dtype,
            safety_checker=None,
            **spec.pretrained_kwargs(),
        ).to(spec.device)
        pipe.set_progress_bar_config(disable=True)
        host.maybe_compile(pipe.transformer, spec)
        self.pipe = pipe

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        torch = self.torch
        prompt = str(self.host.required(request, "prompt"))
        negative_prompt = str(request.get("negative_prompt", ""))
        height = int(self.host.required(request, "height"))
        width = int(self.host.required(request, "width"))
        steps = int(self.host.required(request, "num_steps"))
        guidance = float(self.host.required(request, "guidance_scale"))
        seed = int(request.get("seed", 0))
        if (height, width) != (1024, 1024):
            raise self.host.Error("HunyuanDiT-Distilled supports only 1024x1024 images")
        latents_path = request.get("initial_latents_path")
        if latents_path:
            raw = np.frombuffer(self.host.load_bytes(str(latents_path)), dtype="<f4").copy()
            if raw.size != int(np.prod(LATENT_SHAPE)):
                raise self.host.Error(f"HunyuanDiT latents hold {raw.size} floats; expected {LATENT_SHAPE}")
            noise_cpu = torch.from_numpy(raw.reshape(LATENT_SHAPE))
        else:
            noise_cpu = torch.from_numpy(noise(np.random.RandomState(seed)))

        def run():
            step_rng = np.random.RandomState(seed ^ 0x9E3779B9)

            def replay_noise(shape, *, generator=None, device=None, dtype=None):
                if tuple(shape) != LATENT_SHAPE:
                    raise RuntimeError(f"unexpected DDPM step noise shape: {tuple(shape)}")
                return torch.from_numpy(noise(step_rng)).to(device=device, dtype=dtype)

            with _RNG_PATCH_LOCK:
                latents = noise_cpu.to(device=self.spec.device, dtype=self.spec.dtype)
                with patch("diffusers.schedulers.scheduling_ddpm.randn_tensor", replay_noise):
                    images = self.pipe(
                        prompt=prompt,
                        negative_prompt=negative_prompt,
                        guidance_scale=guidance,
                        num_inference_steps=steps,
                        latents=latents,
                        height=height,
                        width=width,
                        use_resolution_binning=False,
                        output_type="np",
                    ).images
            pixels = np.asarray(images[0], dtype=np.float32)
            if not np.isfinite(pixels).all():
                raise RuntimeError("HunyuanDiT native pipeline returned non-finite pixels")
            return np.clip(pixels, 0.0, 1.0)

        pixels, model_ms = self.host.timed(run)
        return self.host.invocation(self.host.tensor_observation(pixels, artifact_base), model_ms)
