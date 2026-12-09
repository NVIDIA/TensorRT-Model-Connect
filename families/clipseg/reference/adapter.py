# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CLIPSeg's native-resolution foreground probabilities for one text prompt."""

from pathlib import Path
from typing import Any, Mapping


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import AutoProcessor, CLIPSegForImageSegmentation

        self.spec, self.host = spec, host
        self.processor = AutoProcessor.from_pretrained(spec.model, use_fast=False, **spec.pretrained_kwargs())
        self.model = host.maybe_compile(CLIPSegForImageSegmentation.from_pretrained(
            spec.model, device_map=spec.device_map, **spec.model_kwargs()).eval(), spec)
        self.max_length = self.model.config.text_config.max_position_embeddings

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        image = self.host.load_image(str(self.host.required(request, "image_path")))
        prompt = str(self.host.required(request, "prompt"))
        inputs = self.processor(text=[prompt], images=image, padding="max_length", truncation=True,
                                max_length=self.max_length, return_tensors="pt").to(self.spec.device)
        inputs["pixel_values"] = inputs["pixel_values"].to(self.spec.dtype)
        output, model_ms = self.host.timed(lambda: self.model(**inputs).logits)
        probabilities = output.sigmoid()[0].float()
        height, width = probabilities.shape
        return self.host.invocation({"segmented_images": 1, "generated_masks": 1, "num_masks": 1,
                                     "height": height, "width": width, "mask_pixels": height * width,
                                     "masks": probabilities.flatten().cpu().tolist()}, model_ms)
