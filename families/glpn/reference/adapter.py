# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native Transformers GLPNForDepthEstimation spatial-feature reference for ``extract_features``."""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Any, Mapping

_TF32_LOCK = threading.Lock()
STRIDES = (4, 8, 16, 32)


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import GLPNForDepthEstimation, GLPNImageProcessor

        self.spec, self.host = spec, host
        self.height = int(spec.options.get("image_height") or 224)
        self.width = int(spec.options.get("image_width") or 224)
        self.processor = GLPNImageProcessor.from_pretrained(spec.model, **spec.pretrained_kwargs())
        full = (
            GLPNForDepthEstimation.from_pretrained(spec.model, **spec.model_kwargs())
            .to(spec.device, spec.dtype)
            .eval()
        )
        self.encoder = host.maybe_compile(full.glpn, spec)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        import torch

        image = self.host.load_image(str(self.host.required(request, "image_path")))

        def run():
            with _TF32_LOCK:
                prev_m = torch.backends.cuda.matmul.allow_tf32
                prev_c = torch.backends.cudnn.allow_tf32
                try:
                    if self.spec.precision == "fp32":
                        torch.backends.cuda.matmul.allow_tf32 = False
                        torch.backends.cudnn.allow_tf32 = False
                    encoded = self.processor(images=image, return_tensors="pt")
                    pixels = encoded["pixel_values"].to(device=self.spec.device, dtype=self.spec.dtype)
                    if tuple(pixels.shape[-2:]) != (self.height, self.width):
                        raise self.host.Error(
                            f"GLPN expected ({self.height}, {self.width}), got {tuple(pixels.shape[-2:])}"
                        )
                    hidden = self.encoder(pixel_values=pixels, output_hidden_states=True).hidden_states
                    return [feat[0].float().cpu().numpy() for feat in hidden]
                finally:
                    torch.backends.cuda.matmul.allow_tf32 = prev_m
                    torch.backends.cudnn.allow_tf32 = prev_c

        features, model_ms = self.host.timed(run)
        maps = []
        total_elements = 0
        for index, (arr, stride) in enumerate(zip(features, STRIDES), start=1):
            total_elements += int(arr.size)
            maps.append(
                self.host.deferred_values(
                    {
                        "name": f"stage_{index}",
                        "shape": list(arr.shape),
                        "axes": ["channel", "y", "x"],
                        "stride_y": stride,
                        "stride_x": stride,
                    },
                    {"values": arr.reshape(-1)},
                )
            )
        obs = {
            "processed_images": 1,
            "feature_elements": total_elements,
            "processed_image_height": self.height,
            "processed_image_width": self.width,
            "maps": maps,
        }
        return self.host.invocation(obs, model_ms)
