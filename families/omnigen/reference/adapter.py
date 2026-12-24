# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""OmniGen v1 official Diffusers reference adapter, adding OmniGen's required
``<img><|image_N|></img>`` prompt placeholders when input images are supplied."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        import torch
        from diffusers import DiffusionPipeline
        from tensorrt_model_connect.model_support import resolve_model

        self.spec, self.host, self.torch = spec, host, torch
        root = resolve_model(spec.model, spec.revision)
        self.pipe = DiffusionPipeline.from_pretrained(
            root, torch_dtype=spec.dtype, local_files_only=True, trust_remote_code=False
        ).to(spec.device)
        if hasattr(self.pipe, "set_progress_bar_config"):
            self.pipe.set_progress_bar_config(disable=True)
        self.height = int(spec.options.get("height") or 0)
        self.width = int(spec.options.get("width") or 0)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        torch = self.torch
        prompt = str(self.host.required(request, "prompt"))
        paths = request.get("image_paths") or (
            [request["image_path"]] if request.get("image_path") else []
        )
        kwargs: dict[str, Any] = {}
        if paths:
            images = [self.host.load_image(str(p)).convert("RGB") for p in paths]
            kwargs["input_images"] = images
            if "<|image_1|>" not in prompt:
                tags = " ".join(f"<img><|image_{idx}|></img>" for idx in range(1, len(images) + 1))
                prompt = f"{tags} {prompt}".strip()
        kwargs["prompt"] = prompt
        height = request.get("height") if request.get("height") is not None else self.height
        width = request.get("width") if request.get("width") is not None else self.width
        if height:
            kwargs["height"] = int(height)
        if width:
            kwargs["width"] = int(width)
        if request.get("num_steps") is not None:
            kwargs["num_inference_steps"] = int(request["num_steps"])
        if request.get("guidance_scale") is not None:
            kwargs["guidance_scale"] = float(request["guidance_scale"])
        seed = max(int(request.get("seed", 0)), 0)
        kwargs["generator"] = torch.Generator(self.spec.device).manual_seed(seed)

        def run():
            with torch.inference_mode():
                return self.pipe(**kwargs)

        result, model_ms = self.host.timed(run)
        media = np.asarray(result.images)
        return self.host.invocation(
            self.host.tensor_observation(media, artifact_base),
            model_ms,
        )
