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
        from diffusers import MarigoldIntrinsicsPipeline

        self.spec, self.host = spec, host
        pipe = MarigoldIntrinsicsPipeline.from_pretrained(
            spec.model, torch_dtype=spec.dtype, use_safetensors=True, **spec.pretrained_kwargs(),
        ).to(spec.device)
        pipe.set_progress_bar_config(disable=True)
        host.maybe_compile(pipe.unet, spec)
        self.pipe = pipe

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        import torch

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
            prediction = self.pipe(
                image=image,
                latents=latents,
                num_inference_steps=steps,
                processing_resolution=0,
                match_input_resolution=False,
                output_type="np",
            ).prediction
            albedo, material = prediction
            if output_name == "albedo":
                return albedo
            if output_name == "roughness":
                return np.repeat(material[..., :1], 3, axis=-1)
            return np.repeat(material[..., 1:2], 3, axis=-1)

        pixels, model_ms = self.host.timed(run)
        return self.host.invocation(self.host.tensor_observation(pixels, artifact_base), model_ms)
