# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""VidEoMT semantic segmentation reference for ``segment`` (``image_to_semantic_segmentation``)."""

from pathlib import Path
from typing import Any, Mapping


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import AutoModelForUniversalSegmentation, AutoVideoProcessor

        self.spec, self.host = spec, host
        self.processor = AutoVideoProcessor.from_pretrained(spec.model, **spec.pretrained_kwargs())
        self.model = host.maybe_compile(
            AutoModelForUniversalSegmentation.from_pretrained(
                spec.model, **spec.model_kwargs(), attn_implementation="eager", device_map=spec.device_map
            ).eval(),
            spec,
        )

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        image = self.host.load_image(str(self.host.required(request, "image_path")))
        inputs = self.processor(videos=[[image]], return_tensors="pt")
        pixels = inputs["pixel_values_videos"].to(self.spec.device, self.spec.dtype)
        outputs, model_ms = self.host.timed(lambda: self.model(pixel_values_videos=pixels))
        mask = self.processor.post_process_semantic_segmentation(
            outputs, target_sizes=[(image.height, image.width)]
        )[0]
        return self.host.invocation(
            {
                "height": image.height,
                "width": image.width,
                "num_masks": 1,
                "mask_pixels": int(mask.numel()),
                "mask": mask.cpu().flatten().tolist(),
            },
            model_ms,
        )
