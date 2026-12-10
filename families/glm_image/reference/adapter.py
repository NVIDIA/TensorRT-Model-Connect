# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native Diffusers GlmImagePipeline adapter with deterministic AR control and replayed latents."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np

LATENT_CHANNELS = 16


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        import torch
        from diffusers import GlmImagePipeline

        self.spec, self.host, self.torch = spec, host, torch
        pipe = GlmImagePipeline.from_pretrained(
            spec.model,
            torch_dtype=spec.dtype,
            **spec.pretrained_kwargs(),
        ).to(spec.device)
        pipe.set_progress_bar_config(disable=True)
        host.maybe_compile(pipe.transformer, spec)
        self.pipe = pipe

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        torch = self.torch
        prompt = str(self.host.required(request, "prompt"))
        height = int(self.host.required(request, "height"))
        width = int(self.host.required(request, "width"))
        steps = int(self.host.required(request, "num_steps"))
        cfg_scale = float(self.host.required(request, "cfg_scale"))
        ar_do_sample = bool(request.get("ar_do_sample", False))
        seed = max(int(request.get("seed", 0)), 0)
        if height % 8 or width % 8:
            raise self.host.Error("GLM-Image dimensions must be divisible by 8")
        shape = (1, LATENT_CHANNELS, height // 8, width // 8)
        latents_path = request.get("initial_latents_path")
        noise_cpu = None
        if latents_path:
            raw = np.frombuffer(self.host.load_bytes(str(latents_path)), dtype="<f4").copy()
            if raw.size != int(np.prod(shape)):
                raise self.host.Error(f"GLM-Image latents hold {raw.size} floats; expected {shape}")
            noise_cpu = torch.from_numpy(raw.reshape(shape))

        def run():
            latents = (
                noise_cpu.to(device=self.spec.device, dtype=self.spec.dtype)
                if noise_cpu is not None
                else None
            )
            generator = torch.Generator(device=self.spec.device).manual_seed(seed)
            orig_generate = self.pipe.vision_language_encoder.generate

            def controlled_generate(*args, **kwargs):
                kwargs["do_sample"] = ar_do_sample
                if not ar_do_sample:
                    kwargs.pop("temperature", None)
                    kwargs.pop("top_p", None)
                    kwargs.pop("top_k", None)
                return orig_generate(*args, **kwargs)

            self.pipe.vision_language_encoder.generate = controlled_generate
            try:
                call_kwargs = {
                    "prompt": prompt,
                    "height": height,
                    "width": width,
                    "num_inference_steps": steps,
                    "guidance_scale": cfg_scale,
                    "generator": generator,
                    "output_type": "np",
                }
                if latents is not None:
                    call_kwargs["latents"] = latents
                images = self.pipe(**call_kwargs).images
            finally:
                self.pipe.vision_language_encoder.generate = orig_generate
            pixels = np.asarray(images[0], dtype=np.float32)
            if not np.isfinite(pixels).all():
                raise RuntimeError("GLM-Image native pipeline returned non-finite pixels")
            return np.clip(pixels, 0.0, 1.0)

        pixels, model_ms = self.host.timed(run)
        return self.host.invocation(self.host.tensor_observation(pixels, artifact_base), model_ms)
