# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cosmos-Predict2-2B-Video2World's native Diffusers pipeline for ``generate_image``
(``initial_image_text_to_video``), matching families/cosmos2_video/tests/reference.py."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        import torch
        from diffusers import Cosmos2VideoToWorldPipeline

        self.spec, self.host, self.torch = spec, host, torch
        self.pipe = Cosmos2VideoToWorldPipeline.from_pretrained(
            spec.model, torch_dtype=spec.dtype, **spec.pretrained_kwargs()
        ).to(spec.device, spec.dtype)
        self.pipe.text_encoder.set_attn_implementation("eager")
        self.pipe.set_progress_bar_config(disable=True)
        self.max_sequence_length = int(spec.options.get("max_sequence_length") or 64)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        torch, host, pipe = self.torch, self.host, self.pipe
        device, dtype = torch.device(self.spec.device), self.spec.dtype
        prompt = str(host.required(request, "prompt"))
        image = host.load_image(str(host.required(request, "image_path"))).convert("RGB")
        height = int(request.get("height") or image.height)
        width = int(request.get("width") or image.width)
        if image.size != (width, height):
            image = image.resize((width, height))
        num_frames = int(request.get("num_frames") or 5)
        num_steps = int(request.get("num_steps") or 2)
        guidance = float(request.get("guidance_scale", 3.0))
        seed = max(int(request.get("seed", 42)), 0)

        pixels = np.asarray(image, dtype=np.float32) / 255.0
        temporal_frames = (num_frames - 1) // 4 + 1
        latent_h, latent_w = height // 8, width // 8
        generator = torch.Generator("cpu").manual_seed(seed)
        noise = torch.randn((2, 1, 16, temporal_frames, latent_h, latent_w), generator=generator).to(
            device=device, dtype=dtype
        )

        def run() -> np.ndarray:
            context, negative = pipe.encode_prompt(
                prompt=prompt,
                negative_prompt=str(request.get("negative_prompt") or ""),
                do_classifier_free_guidance=guidance > 1.0,
                max_sequence_length=self.max_sequence_length,
                device=device,
                dtype=dtype,
            )
            video = torch.from_numpy(pixels).permute(2, 0, 1)[None, :, None].to(device=device, dtype=dtype)
            video = (video * 2.0 - 1.0).repeat(1, 1, num_frames, 1, 1)
            posterior = pipe.vae.encode(video).latent_dist
            means = torch.tensor(pipe.vae.config.latents_mean, device=device, dtype=dtype)[None, :, None, None, None]
            stds = torch.tensor(pipe.vae.config.latents_std, device=device, dtype=dtype)[None, :, None, None, None]
            conditioning = (posterior.mean + posterior.std * noise[0] - means) / stds * pipe.scheduler.config.sigma_data
            latents = noise[1] * pipe.scheduler.config.sigma_max
            indicator = torch.zeros((1, 1, temporal_frames, 1, 1), device=device, dtype=dtype)
            indicator[:, :, 0] = 1.0
            mask = indicator.expand(1, 1, temporal_frames, latent_h, latent_w).contiguous()
            padding = torch.zeros((1, 1, height, width), device=device, dtype=dtype)
            pipe.scheduler.set_timesteps(
                sigmas=torch.linspace(0, 1, num_steps, dtype=torch.float64), device=device
            )
            if len(pipe.scheduler.sigmas) >= 2:
                pipe.scheduler.sigmas[-1] = pipe.scheduler.sigmas[-2]
            for index, timestep in enumerate(pipe.scheduler.timesteps):
                sigma = pipe.scheduler.sigmas[index].to(device=device, dtype=dtype)
                t = sigma / (sigma + 1.0)
                hidden = indicator * conditioning + (1.0 - indicator) * latents * (1.0 - t)
                time_step = indicator * (0.0001 / 1.0001) + (1.0 - indicator) * t

                def prediction(embeds: Any) -> Any:
                    value = pipe.transformer(
                        hidden_states=hidden,
                        timestep=time_step,
                        encoder_hidden_states=embeds,
                        condition_mask=mask,
                        padding_mask=padding,
                        fps=16,
                        return_dict=False,
                    )[0]
                    denoised_val = (1.0 - t) * latents - t * value
                    return indicator * conditioning + (1.0 - indicator) * denoised_val

                denoised = prediction(context)
                if guidance > 1.0:
                    denoised = denoised + guidance * (denoised - prediction(negative))
                derivative = (latents - denoised) / sigma
                latents = pipe.scheduler.step(derivative, timestep, latents, return_dict=False)[0]
            decoded = pipe.vae.decode(
                latents * stds / pipe.scheduler.config.sigma_data + means, return_dict=False
            )[0]
            return (decoded[0].permute(1, 2, 3, 0).float().cpu().numpy() * 0.5 + 0.5).clip(0.0, 1.0)

        video, model_ms = host.timed(run)
        return host.invocation(
            {
                **host.tensor_observation(video, artifact_base),
                "media_type": "video",
                "num_frames": int(video.shape[0]),
                "height": int(video.shape[1]),
                "width": int(video.shape[2]),
            },
            model_ms,
        )
