# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native Diffusers MarigoldIntrinsicsPipeline adapter for appearance-map qualification."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np

OUTPUTS = ("albedo", "roughness", "metallicity")


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        import torch
        from diffusers import MarigoldIntrinsicsPipeline

        self.spec, self.host, self.torch = spec, host, torch
        pipe = MarigoldIntrinsicsPipeline.from_pretrained(
            spec.model, torch_dtype=spec.dtype, use_safetensors=True, **spec.pretrained_kwargs(),
        ).to(spec.device)
        pipe.set_progress_bar_config(disable=True)
        # Precompute the empty prompt embedding once, matching MarigoldIntrinsicsPipeline's cache.
        with torch.inference_mode():
            text_inputs = pipe.tokenizer(
                "",
                padding="do_not_pad",
                max_length=pipe.tokenizer.model_max_length,
                truncation=True,
                return_tensors="pt",
            )
            self.empty_text_embedding = pipe.text_encoder(
                text_inputs.input_ids.to(spec.device),
            )[0].to(device=spec.device, dtype=spec.dtype)
        host.maybe_compile(pipe.unet, spec)
        self.pipe = pipe

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        torch = self.torch
        if request.get("prompt"):
            raise self.host.Error("marigold requires an empty prompt")
        output_name = str(request.get("output", "albedo"))
        if output_name not in OUTPUTS:
            raise self.host.Error(f"marigold output must be one of {OUTPUTS}")
        steps = int(request.get("num_steps", 4))
        image = self.host.load_image(str(self.host.required(request, "image_path")))
        if image.height % 8 or image.width % 8:
            raise self.host.Error("marigold image dimensions must be divisible by 8")
        latents_path = str(self.host.required(request, "initial_latents_path"))
        shape = (1, 8, image.height // 8, image.width // 8)
        raw = np.frombuffer(self.host.load_bytes(latents_path), dtype="<f4").copy()
        if raw.size != int(np.prod(shape)):
            raise self.host.Error(f"marigold latents hold {raw.size} floats; expected {shape}")
        latents = torch.from_numpy(raw.reshape(shape)).to(device=self.spec.device, dtype=self.spec.dtype)

        def run():
            # Decode only the requested map latent so the timed native workload matches TRTMC's single VAE decode.
            processed, padding, _ = self.pipe.image_processor.preprocess(
                image, 0, "bilinear", self.spec.device, self.spec.dtype,
            )
            image_latent, pred_latent = self.pipe.prepare_latents(processed, latents, None, 1, 1)
            self.pipe.scheduler.set_timesteps(steps, device=self.spec.device)
            for timestep in self.pipe.scheduler.timesteps:
                combined = torch.cat([image_latent, pred_latent], dim=1)
                noise = self.pipe.unet(
                    combined, timestep, encoder_hidden_states=self.empty_text_embedding, return_dict=False,
                )[0]
                pred_latent = self.pipe.scheduler.step(noise, timestep, pred_latent).prev_sample
            channels = self.pipe.vae.config.latent_channels
            selected = (
                pred_latent[:, :channels]
                if output_name == "albedo"
                else pred_latent[:, channels : 2 * channels]
            )
            decoded = self.pipe.decode_prediction(selected)
            decoded = self.pipe.image_processor.unpad_image(decoded, padding)
            pixels = self.pipe.image_processor.pt_to_numpy(decoded)[0]
            if output_name == "albedo":
                return pixels
            if output_name == "roughness":
                return np.repeat(pixels[..., :1], 3, axis=-1)
            return np.repeat(pixels[..., 1:2], 3, axis=-1)

        pixels, model_ms = self.host.timed(run)
        return self.host.invocation(self.host.tensor_observation(pixels, artifact_base), model_ms)
