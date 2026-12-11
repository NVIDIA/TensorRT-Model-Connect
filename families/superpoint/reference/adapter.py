# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native Transformers SuperPoint dense spatial-feature reference for ``extract_features``."""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Any, Mapping

import numpy as np

_TF32_LOCK = threading.Lock()
HEIGHT = 480
WIDTH = 640


def _make_dense_module(model):
    import torch
    import torch.nn.functional as F

    class _DenseSuperPoint(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, pixels):
            encoded = self.inner.encoder(pixels)[0]
            scores = self.inner.keypoint_decoder
            descriptors = self.inner.descriptor_decoder
            logits = scores.conv_score_b(F.relu(scores.conv_score_a(encoded)))
            heatmap = F.pixel_shuffle(logits.softmax(1)[:, :-1], 8)
            dense = F.normalize(
                descriptors.conv_descriptor_b(F.relu(descriptors.conv_descriptor_a(encoded))),
                p=2,
                dim=1,
            )
            return heatmap, dense

    return _DenseSuperPoint(model)


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import AutoModelForKeypointDetection

        self.spec, self.host = spec, host
        base = (
            AutoModelForKeypointDetection.from_pretrained(spec.model, **spec.model_kwargs())
            .to(spec.device, spec.dtype)
            .eval()
        )
        self.dense = host.maybe_compile(_make_dense_module(base).eval(), spec)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        import torch

        image = self.host.load_image(str(self.host.required(request, "image_path")))
        if (image.height, image.width) != (HEIGHT, WIDTH):
            raise self.host.Error(
                f"SuperPoint expects {HEIGHT}x{WIDTH} grayscale RGB image, got {image.height}x{image.width}"
            )
        arr = np.asarray(image, dtype=np.uint8)
        if arr.ndim != 3 or arr.shape[2] != 3 or not (
            np.array_equal(arr[:, :, 0], arr[:, :, 1]) and np.array_equal(arr[:, :, 0], arr[:, :, 2])
        ):
            raise self.host.Error("SuperPoint expects equal grayscale RGB channels")
        gray_cpu = torch.from_numpy(arr[:, :, 0].astype(np.float32)[None, None] / 255.0)

        def run():
            with _TF32_LOCK:
                prev_m = torch.backends.cuda.matmul.allow_tf32
                prev_c = torch.backends.cudnn.allow_tf32
                try:
                    if self.spec.precision == "fp32":
                        torch.backends.cuda.matmul.allow_tf32 = False
                        torch.backends.cudnn.allow_tf32 = False
                    pixels = gray_cpu.to(device=self.spec.device, dtype=self.spec.dtype)
                    heatmap, dense = self.dense(pixels)
                    return heatmap[0].float().cpu().numpy(), dense[0].float().cpu().numpy()
                finally:
                    torch.backends.cuda.matmul.allow_tf32 = prev_m
                    torch.backends.cudnn.allow_tf32 = prev_c

        (heatmap, dense), model_ms = self.host.timed(run)
        maps = [
            self.host.deferred_values(
                {
                    "name": "score_map",
                    "shape": list(heatmap.shape),
                    "axes": ["channel", "y", "x"],
                    "stride_y": 1,
                    "stride_x": 1,
                },
                {"values": heatmap.reshape(-1)},
            ),
            self.host.deferred_values(
                {
                    "name": "descriptors",
                    "shape": list(dense.shape),
                    "axes": ["channel", "y", "x"],
                    "stride_y": 8,
                    "stride_x": 8,
                },
                {"values": dense.reshape(-1)},
            ),
        ]
        obs = {
            "processed_images": 1,
            "feature_elements": int(heatmap.size + dense.size),
            "processed_image_height": HEIGHT,
            "processed_image_width": WIDTH,
            "maps": maps,
        }
        return self.host.invocation(obs, model_ms)
