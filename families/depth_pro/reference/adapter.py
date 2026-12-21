# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Depth Pro's Transformers model for ``geometry`` (``image_to_metric_geometry``),
as tests/test_e2e.py runs it: disables cuDNN during forward to avoid a >100 GiB workspace
allocation in the FP32 decoder, post-processes metric depth and focal length to the original
image size, and writes ``.depth.f32``, ``.points.f32``, and ``.mask.u8`` artifacts."""

from pathlib import Path
from typing import Any, Mapping

import numpy as np


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import AutoImageProcessor, DepthProForDepthEstimation

        self.spec, self.host = spec, host
        self.processor = AutoImageProcessor.from_pretrained(spec.model, **spec.pretrained_kwargs())
        self.model = host.maybe_compile(DepthProForDepthEstimation.from_pretrained(
            spec.model, **spec.model_kwargs(), attn_implementation="sdpa"
        ).to(spec.device, spec.dtype).eval(), spec)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        import torch

        image = self.host.load_image(str(self.host.required(request, "image_path")))
        height, width = image.height, image.width
        encoding = self.processor(images=image, return_tensors="pt")
        batch = {key: value.to(self.spec.device, self.spec.dtype) if value.is_floating_point()
                 else value.to(self.spec.device) for key, value in encoding.items()}

        def run() -> Any:
            previous_cudnn = torch.backends.cudnn.enabled
            torch.backends.cudnn.enabled = False
            try:
                return self.model(**batch)
            finally:
                torch.backends.cudnn.enabled = previous_cudnn

        outputs, model_ms = self.host.timed(run)
        prediction = self.processor.post_process_depth_estimation(
            outputs, target_sizes=[(height, width)])[0]
        depth = np.asarray(prediction["predicted_depth"].float().cpu().numpy(), dtype="<f4")
        focal = float(prediction["focal_length"])
        mask = (np.isfinite(depth) & (depth > 0.0)).astype(np.uint8)
        y_grid, x_grid = np.indices((height, width), dtype=np.float32)
        points = np.stack(
            ((x_grid - width / 2.0) * depth / focal, (y_grid - height / 2.0) * depth / focal, depth),
            axis=-1,
        ).astype("<f4")
        paths = {
            "points_artifact": Path(f"{artifact_base}.points.f32"),
            "depth_artifact": Path(f"{artifact_base}.depth.f32"),
            "valid_mask_artifact": Path(f"{artifact_base}.mask.u8"),
        }
        files = {
            paths["points_artifact"]: points,
            paths["depth_artifact"]: depth,
            paths["valid_mask_artifact"]: mask,
        }
        observation = {
            "geometry_images": 1, "height": height, "width": width,
            "valid_pixels": int(mask.sum()), "units": "meters",
            "normalized_intrinsics": [
                [focal / float(width), 0.0, 0.5],
                [0.0, focal / float(height), 0.5],
                [0.0, 0.0, 1.0],
            ],
            **{name: str(path.resolve()) for name, path in paths.items()},
        }
        return self.host.invocation(self.host.deferred_files(observation, files), model_ms)
