# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Diffusers DDPM denoising with the family's portable noise stream."""

from pathlib import Path
from typing import Any, Mapping
from unittest.mock import patch

import numpy as np

from families.ddpm.reference.noise import gaussian_draws


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from diffusers import DDPMScheduler, UNet2DModel

        self.spec, self.host = spec, host
        self.scheduler = DDPMScheduler.from_pretrained(spec.model, **spec.pretrained_kwargs())
        self.model = UNet2DModel.from_pretrained(
            spec.model, use_safetensors=True, torch_dtype=spec.dtype, **spec.pretrained_kwargs(),
        ).to(spec.device).eval()

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        import torch

        path = str(self.host.required(request, "initial_latents_path"))
        noise = np.frombuffer(self.host.load_bytes(path), dtype="<f4").copy().reshape(1, 3, 32, 32)
        latents = torch.from_numpy(noise).to(device=self.spec.device, dtype=self.spec.dtype)
        self.scheduler.set_timesteps(int(request["num_steps"]))

        def denoise():
            image = latents
            with patch("diffusers.schedulers.scheduling_ddpm.randn_tensor", gaussian_draws(int(request["seed"]))):
                for timestep in self.scheduler.timesteps:
                    residual = self.model(image, timestep).sample
                    image = self.scheduler.step(residual, timestep, image).prev_sample
            return (image / 2 + 0.5).clamp(0, 1).permute(0, 2, 3, 1)

        images, model_ms = self.host.timed(denoise)
        return self.host.invocation(self.host.tensor_observation(images, artifact_base), model_ms)
