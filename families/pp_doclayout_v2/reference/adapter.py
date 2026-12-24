# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""PP-DocLayoutV2 Transformers reference for ``detect`` (``image_to_boxes``)."""

from pathlib import Path
from typing import Any, Mapping


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import PPDocLayoutV2ForObjectDetection, PPDocLayoutV2ImageProcessor

        self.spec, self.host = spec, host
        self.processor = PPDocLayoutV2ImageProcessor.from_pretrained(spec.model, **spec.pretrained_kwargs())
        self.model = host.maybe_compile(
            PPDocLayoutV2ForObjectDetection.from_pretrained(
                spec.model, **spec.model_kwargs(), device_map=spec.device_map
            ).eval(),
            spec,
        )

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        image = self.host.load_image(str(self.host.required(request, "image_path")))
        inputs = self.processor(images=image, return_tensors="pt")
        batch = {
            k: (v.to(self.spec.device, self.spec.dtype) if v.is_floating_point() else v.to(self.spec.device))
            if hasattr(v, "to")
            else v
            for k, v in inputs.items()
        }
        outputs, model_ms = self.host.timed(lambda: self.model(**batch))
        parsed = self.processor.post_process_object_detection(
            outputs, target_sizes=[(image.height, image.width)]
        )[0]
        boxes = [float(coord) for box in parsed["boxes"].tolist() for coord in box]
        scores = [float(score) for score in parsed["scores"].tolist()]
        class_ids = [int(label) for label in parsed["labels"].tolist()]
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
