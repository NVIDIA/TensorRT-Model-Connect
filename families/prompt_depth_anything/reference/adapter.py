# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prompt Depth Anything (no-prompt) Transformers reference for ``depth`` (``monocular_depth``)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import (
            PromptDepthAnythingForDepthEstimation,
            PromptDepthAnythingImageProcessor,
        )

        self.spec, self.host = spec, host
        self.processor = PromptDepthAnythingImageProcessor.from_pretrained(
            spec.model, **spec.pretrained_kwargs()
        )
        self.model = host.maybe_compile(
            PromptDepthAnythingForDepthEstimation.from_pretrained(
                spec.model, **spec.model_kwargs(), attn_implementation="eager"
            )
            .to(spec.device, spec.dtype)
            .eval(),
            spec,
        )

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        image = self.host.load_image(str(self.host.required(request, "image_path")))
        if image.width != image.height:
            raise self.host.Error("prompt_depth_anything requires square RGB images")
        inputs = self.processor(images=image, return_tensors="pt", input_data_format="channels_last")
        pixels_cpu = inputs["pixel_values"]

        def run():
            pixels = pixels_cpu.to(device=self.spec.device, dtype=self.spec.dtype)
            outputs = self.model(pixel_values=pixels)
            predicted = self.processor.post_process_depth_estimation(
                outputs, target_sizes=[(image.height, image.width)]
            )[0]["predicted_depth"]
            return predicted.float().flatten().cpu().numpy()

        depth, model_ms = self.host.timed(run)
        observation = self.host.deferred_values(
            {
                "depth_images": 1,
                "depth_pixels": int(depth.size),
                "height": image.height,
                "width": image.width,
            },
            {"depth": depth},
        )
        return self.host.invocation(observation, model_ms)
