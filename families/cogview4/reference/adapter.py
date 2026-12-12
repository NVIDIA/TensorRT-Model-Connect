# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native Diffusers CogView4Pipeline adapter with replayed initial latents and cfg_scale."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np

LATENT_CHANNELS = 16
MAX_SEQUENCE_LENGTH = 256


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        import torch
        from diffusers import CogView4Pipeline

        self.spec, self.host, self.torch = spec, host, torch
        pipe = CogView4Pipeline.from_pretrained(
            spec.model,
            torch_dtype=spec.dtype,
            use_safetensors=True,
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
        cfg_scale = float(self.host.required(request, "cfg_scale"))
        seed = max(int(request.get("seed", 0)), 0)
        if height % 8 or width % 8:
            raise self.host.Error("CogView4 image dimensions must be divisible by 8")
        shape = (1, LATENT_CHANNELS, height // 8, width // 8)
        latents_path = str(self.host.required(request, "initial_latents_path"))
        raw = np.frombuffer(self.host.load_bytes(latents_path), dtype="<f4").copy()
        if raw.size != int(np.prod(shape)):
            raise self.host.Error(f"CogView4 latents hold {raw.size} floats; expected {shape}")
        noise_cpu = torch.from_numpy(raw.reshape(shape))

        def run():
            latents = noise_cpu.to(device=self.spec.device, dtype=torch.float32)
            generator = torch.Generator(device=self.spec.device).manual_seed(seed)
            images = self.pipe(
                prompt=prompt,
                negative_prompt=negative_prompt,
                height=height,
                width=width,
                max_sequence_length=MAX_SEQUENCE_LENGTH,
                num_inference_steps=steps,
                guidance_scale=cfg_scale,
                latents=latents,
                generator=generator,
                output_type="np",
            ).images
            pixels = np.asarray(images[0], dtype=np.float32)
            if not np.isfinite(pixels).all():
                raise RuntimeError("CogView4 native pipeline returned non-finite pixels")
            return np.clip(pixels, 0.0, 1.0)

        pixels, model_ms = self.host.timed(run)
        return self.host.invocation(self.host.tensor_observation(pixels, artifact_base), model_ms)
