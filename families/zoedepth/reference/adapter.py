# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ZoeDepth's Transformers reference for ``depth`` (``monocular_depth``),
matching families/zoedepth/tests/test_e2e.py."""

from pathlib import Path
from typing import Any, Mapping


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import ZoeDepthForDepthEstimation, ZoeDepthImageProcessor

        self.spec, self.host = spec, host
        self.processor = ZoeDepthImageProcessor.from_pretrained(spec.model, **spec.pretrained_kwargs())
        self.model = host.maybe_compile(
            ZoeDepthForDepthEstimation.from_pretrained(
                spec.model, **spec.model_kwargs(), attn_implementation="eager"
            )
            .to(spec.device, spec.dtype)
            .eval(),
            spec,
        )

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        image = self.host.load_image(str(self.host.required(request, "image_path")))
        inputs = self.processor(images=image, return_tensors="pt")
        pixels = inputs["pixel_values"].to(self.spec.device, self.spec.dtype)
        output, model_ms = self.host.timed(lambda: self.model(pixel_values=pixels))
        depth = self.processor.post_process_depth_estimation(
            output, source_sizes=[(image.height, image.width)]
        )[0]["predicted_depth"].float().cpu().numpy()
        return self.host.invocation(
            self.host.deferred_values({
                "depth_images": 1,
                "depth_pixels": int(depth.size),
                "height": image.height,
                "width": image.width,
            }, {"depth": depth}),
            model_ms,
        )
