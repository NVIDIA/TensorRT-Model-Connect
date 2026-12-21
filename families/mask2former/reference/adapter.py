# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Mask2Former's Transformers model for ``segment`` (``image_to_semantic_segmentation``),
as tests/test_e2e.py runs it: Mask2FormerImageProcessor + Mask2FormerForUniversalSegmentation
post-processed at the original image size."""

from pathlib import Path
from typing import Any, Mapping


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import Mask2FormerForUniversalSegmentation, Mask2FormerImageProcessor

        self.spec, self.host = spec, host
        self.processor = Mask2FormerImageProcessor.from_pretrained(spec.model, **spec.pretrained_kwargs())
        self.model = host.maybe_compile(Mask2FormerForUniversalSegmentation.from_pretrained(
            spec.model, **spec.model_kwargs()).to(spec.device, spec.dtype).eval(), spec)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        image = self.host.load_image(str(self.host.required(request, "image_path")))
        inputs = self.processor(images=image, return_tensors="pt")
        pixels = inputs["pixel_values"].to(self.spec.device, self.spec.dtype)
        outputs, model_ms = self.host.timed(lambda: self.model(pixel_values=pixels))
        mask = self.processor.post_process_semantic_segmentation(
            outputs, target_sizes=[(image.height, image.width)])[0].cpu().numpy()
        return self.host.invocation(self.host.deferred_values({
            "segmented_images": 1, "num_masks": 1, "mask_pixels": int(mask.size),
            "height": image.height, "width": image.width,
        }, {"mask": mask}), model_ms)
