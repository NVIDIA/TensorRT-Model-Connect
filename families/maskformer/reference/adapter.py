# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MaskFormer semantic label maps at the original image resolution."""

from pathlib import Path
from typing import Any, Mapping

from families.maskformer.config import DEFAULT_SIZE


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import MaskFormerForInstanceSegmentation, MaskFormerImageProcessor

        self.spec, self.host = spec, host
        self.processor = MaskFormerImageProcessor.from_pretrained(spec.model, **spec.pretrained_kwargs())
        self.model = MaskFormerForInstanceSegmentation.from_pretrained(
            spec.model, device_map=spec.device_map, **spec.model_kwargs()
        ).eval()

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        image = self.host.load_image(str(self.host.required(request, "image_path")))
        height, width = DEFAULT_SIZE
        inputs = self.processor(images=image, size={"height": height, "width": width}, return_tensors="pt")
        pixels = inputs["pixel_values"].to(self.spec.device, self.spec.dtype)
        outputs, model_ms = self.host.timed(lambda: self.model(pixel_values=pixels))
        mask = self.processor.post_process_semantic_segmentation(
            outputs, target_sizes=[(image.height, image.width)],
        )[0]
        return self.host.invocation(
            {"height": image.height, "width": image.width, "num_masks": 1,
             "mask_pixels": mask.numel(), "mask": mask.flatten().tolist()}, model_ms,
        )
