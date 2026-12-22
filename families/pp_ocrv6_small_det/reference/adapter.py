# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""PP-OCRv6 small/tiny text detection reference for ``detect`` (``image_to_boxes``)."""

from pathlib import Path
from typing import Any, Mapping


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import PPOCRV5ServerDetImageProcessor, PPOCRV6SmallDetForObjectDetection

        self.spec, self.host = spec, host
        self.processor = PPOCRV5ServerDetImageProcessor.from_pretrained(spec.model, **spec.pretrained_kwargs())
        self.model = host.maybe_compile(
            PPOCRV6SmallDetForObjectDetection.from_pretrained(
                spec.model, **spec.model_kwargs(), device_map=spec.device_map
            ).eval(),
            spec,
        )

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        image = self.host.load_image(str(self.host.required(request, "image_path")))
        encoded = self.processor(images=image, return_tensors="pt")
        pixels = encoded["pixel_values"].to(self.spec.device, self.spec.dtype)
        prediction, model_ms = self.host.timed(lambda: self.model(pixel_values=pixels))
        detections = self.processor.post_process_object_detection(
            prediction,
            target_sizes=encoded["target_sizes"],
            threshold=0.2,
            box_threshold=0.4,
            max_candidates=3000,
            unclip_ratio=1.4,
        )[0]
        boxes: list[float] = []
        for polygon in detections["boxes"].tolist():
            xs, ys = zip(*polygon, strict=True)
            boxes.extend((float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))))
        scores = [float(score) for score in detections["scores"].tolist()]
        class_ids = [int(label) for label in detections["labels"].tolist()]
        return self.host.invocation(
            {
                "detected_images": 1,
                "detections": len(scores),
                "boxes": boxes,
                "scores": scores,
                "class_ids": class_ids,
                "coordinates": "xyxy",
                "units": "pixels",
                "image_height": image.height,
                "image_width": image.width,
            },
            model_ms,
        )
