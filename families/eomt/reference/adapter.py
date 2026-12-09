# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""EoMT semantic class composition with the checkpoint processor's unpadding."""

from pathlib import Path
from typing import Any, Mapping


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import AutoImageProcessor, AutoModelForUniversalSegmentation

        self.spec, self.host = spec, host
        self.processor = AutoImageProcessor.from_pretrained(spec.model, **spec.pretrained_kwargs())
        self.model = AutoModelForUniversalSegmentation.from_pretrained(
            spec.model, device_map=spec.device_map, **spec.model_kwargs()
        ).eval()

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        import torch

        image = self.host.load_image(str(self.host.required(request, "image_path")))
        inputs = self.processor(images=image, return_tensors="pt")
        pixels = inputs["pixel_values"].to(self.spec.device, self.spec.dtype)
        outputs, model_ms = self.host.timed(lambda: self.model(pixel_values=pixels))
        height = self.processor.size["shortest_edge"]
        width = self.processor.size.get("longest_edge") or height
        masks = torch.nn.functional.interpolate(outputs.masks_queries_logits, size=(height, width), mode="bilinear")
        classes = outputs.class_queries_logits.softmax(dim=-1)[..., :-1]
        logits = torch.einsum("bqc,bqhw->bchw", classes, masks.sigmoid())
        scores = self.processor.unpad_image(
            logits, target_sizes=[(image.height, image.width)], size=self.processor.size,
        )[0]
        mask = scores.argmax(dim=0)
        return self.host.invocation(
            {"height": image.height, "width": image.width, "num_masks": 1,
             "mask_pixels": mask.numel(), "mask": mask.flatten().tolist()}, model_ms,
        )
