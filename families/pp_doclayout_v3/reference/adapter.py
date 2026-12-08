# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""PP-DocLayoutV3's Transformers reference for ``analyze_layout`` (``document_layout``),
matching families/pp_doclayout_v3/tests/test_e2e.py."""

from pathlib import Path
from typing import Any, Mapping


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import AutoImageProcessor, AutoModelForObjectDetection

        self.spec, self.host = spec, host
        self.processor = AutoImageProcessor.from_pretrained(spec.model, **spec.pretrained_kwargs())
        self.model = host.maybe_compile(AutoModelForObjectDetection.from_pretrained(
            spec.model, **spec.model_kwargs()
        ).to(spec.device, spec.dtype).eval(), spec)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        image = self.host.load_image(str(self.host.required(request, "image_path")))
        inputs = self.processor(images=image, return_tensors="pt")
        batch = {
            key: value.to(self.spec.device, self.spec.dtype) if value.is_floating_point()
            else value.to(self.spec.device)
            for key, value in inputs.items()
        }
        outputs, model_ms = self.host.timed(lambda: self.model(**batch))
        parsed = self.processor.post_process_object_detection(
            outputs, target_sizes=[(image.height, image.width)], threshold=0.5
        )[0]
        boxes = [float(coord) for box in parsed["boxes"].tolist() for coord in box]
        scores = [float(score) for score in parsed["scores"].tolist()]
        class_ids = [int(label) for label in parsed["labels"].tolist()]
        return self.host.invocation({
            "detected_images": 1,
            "detections": len(scores),
            "boxes": boxes,
            "scores": scores,
            "class_ids": class_ids,
            "coordinates": "xyxy",
            "units": "pixels",
            "image_height": image.height,
            "image_width": image.width,
        }, model_ms)
