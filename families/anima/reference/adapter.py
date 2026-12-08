# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Anima ModularPipeline using the same initial noise as the TRTMC request."""

from pathlib import Path
from typing import Any, Mapping

import numpy as np


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from diffusers import ModularPipeline

        self.spec, self.host = spec, host
        self.pipe = ModularPipeline.from_pretrained(spec.model, **spec.pretrained_kwargs())
        self.pipe.load_components(dtype=spec.dtype)
        self.pipe.to(spec.device)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        import torch
        from torch.nn.attention import sdpa_kernel, SDPBackend

        guidance = float(self.host.required(request, "guidance_scale"))
        if guidance != self.pipe.guider.config.guidance_scale:
            raise self.host.Error("Anima request guidance_scale must match the checkpoint guider")
        path = str(self.host.required(request, "initial_latents_path"))
        noise = np.frombuffer(self.host.load_bytes(path), dtype="<f4").copy().reshape(1, 16, 1, 8, 8)
        latents = torch.from_numpy(noise).to(device=self.spec.device, dtype=self.spec.dtype)
        with sdpa_kernel(SDPBackend.MATH):
            result, model_ms = self.host.timed(
                lambda: self.pipe(
                    prompt=request["prompt"], negative_prompt=request.get("negative_prompt", ""),
                    height=64, width=64, max_sequence_length=64, num_inference_steps=int(request["num_steps"]),
                    latents=latents, output_type="np",
                )
            )
        return self.host.invocation(self.host.tensor_observation(result.images, artifact_base), model_ms)
