# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ViTPose's Transformers pose estimator for ``detect_points`` (``image_text_to_points``),
as tests/test_e2e.py runs it: crops/warps the person box (defaulting to the full image)
through AutoProcessor + VitPoseForPoseEstimation and decodes positive-score keypoints."""

from pathlib import Path
from typing import Any, Mapping


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import AutoProcessor, VitPoseForPoseEstimation

        self.spec, self.host = spec, host
        self.processor = AutoProcessor.from_pretrained(spec.model, **spec.pretrained_kwargs())
        self.model = host.maybe_compile(VitPoseForPoseEstimation.from_pretrained(
            spec.model, **spec.model_kwargs()
        ).to(spec.device, spec.dtype).eval(), spec)
        self.labels = [
            str(self.model.config.id2label[index]) for index in range(len(self.model.config.id2label))
        ]

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        image = self.host.load_image(str(self.host.required(request, "image_path")))
        box = request.get("person_box")
        if box is None:
            coco = [[0.0, 0.0, float(image.width), float(image.height)]]
        else:
            x0, y0, x1, y1 = (float(v) for v in box)
            coco = [[x0, y0, x1 - x0, y1 - y0]]
        encoding = self.processor(image, boxes=[coco], return_tensors="pt")
        pixels = encoding["pixel_values"].to(self.spec.device, self.spec.dtype)
        outputs, model_ms = self.host.timed(lambda: self.model(pixel_values=pixels))
        pose = self.processor.post_process_pose_estimation(outputs, boxes=[coco])[0][0]
        keypoints = pose["keypoints"].float().cpu().numpy()
        raw_scores = pose["scores"].float().cpu().numpy()
        points: list[float] = []
        scores: list[float] = []
        labels: list[str] = []
        for index, label in enumerate(self.labels):
            if float(raw_scores[index]) > 0.0:
                points.extend([float(keypoints[index, 0]), float(keypoints[index, 1])])
                scores.append(float(raw_scores[index]))
                labels.append(label)
        return self.host.invocation({
            "detected_images": 1,
            "keypoints": len(labels),
            "image_height": image.height,
            "image_width": image.width,
            "points": points,
            "scores": scores,
            "labels": labels,
            "shape": [len(labels), 2],
            "coordinates": "xy",
            "units": "pixels",
        }, model_ms)
