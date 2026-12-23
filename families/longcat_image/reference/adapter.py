# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""LongCat-Image-Edit official Diffusers reference adapter,
matching families/longcat_image/tests/test_e2e.py."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        import torch
        from diffusers import LongCatImageEditPipeline

        self.spec, self.host, self.torch = spec, host, torch
        pipe = LongCatImageEditPipeline.from_pretrained(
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
        image_path = request.get("image_path") or ((request.get("image_paths") or [None])[0])
        if not image_path:
            raise self.host.Error("LongCat-Image-Edit requires image_path")
        image = self.host.load_image(str(image_path)).convert("RGB")
        steps = int(request.get("num_steps") or 50)
        guidance = float(request.get("guidance_scale", 4.5))
        negative_prompt = str(request.get("negative_prompt") or "")
        seed = max(int(request.get("seed", 0)), 0)

        def run() -> np.ndarray:
            generator = torch.Generator(self.spec.device).manual_seed(seed)
            with torch.inference_mode():
                result = self.pipe(
                    image=image,
                    prompt=prompt,
                    negative_prompt=negative_prompt,
                    num_inference_steps=steps,
                    guidance_scale=guidance,
                    generator=generator,
                    output_type="np",
                )
            return np.asarray(result.images, dtype=np.float32)

        media, model_ms = self.host.timed(run)
        return self.host.invocation(self.host.tensor_observation(media, artifact_base), model_ms)
