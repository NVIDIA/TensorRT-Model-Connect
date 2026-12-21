# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""DPT's official depth prediction and resampling to the input image's dimensions."""

from pathlib import Path
from typing import Any, Mapping


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import DPTForDepthEstimation, DPTImageProcessor

        self.spec, self.host = spec, host
        self.processor = DPTImageProcessor.from_pretrained(spec.model, **spec.pretrained_kwargs())
        self.model = host.maybe_compile(DPTForDepthEstimation.from_pretrained(
            spec.model, device_map=spec.device_map, **spec.model_kwargs()).eval(), spec)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        image = self.host.load_image(str(self.host.required(request, "image_path")))
        inputs = self.processor(images=image, return_tensors="pt")
        pixels = inputs["pixel_values"].to(self.spec.device, self.spec.dtype)
        output, model_ms = self.host.timed(lambda: self.model(pixel_values=pixels))
        depth = self.processor.post_process_depth_estimation(
            output, target_sizes=[(image.height, image.width)])[0]["predicted_depth"]
        return self.host.invocation({"depth_images": 1, "depth_pixels": depth.numel(),
                                     "height": image.height, "width": image.width,
                                     "depth": depth.float().flatten().cpu().tolist()}, model_ms)
