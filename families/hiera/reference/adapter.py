# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native Transformers HieraModel reference for ``extract_features`` (``image_to_pooled_features``)."""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Any, Mapping

_TF32_LOCK = threading.Lock()


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import AutoImageProcessor, HieraModel

        self.spec, self.host = spec, host
        self.processor = AutoImageProcessor.from_pretrained(
            spec.model, use_fast=False, **spec.pretrained_kwargs()
        )
        self.model = host.maybe_compile(
            HieraModel.from_pretrained(spec.model, **spec.model_kwargs())
            .to(spec.device, spec.dtype)
            .eval(),
            spec,
        )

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
                    out = self.model(pixel_values=pixels).pooler_output[0].float()
                    return out.cpu().numpy()
                finally:
                    torch.backends.cuda.matmul.allow_tf32 = prev_m
                    torch.backends.cudnn.allow_tf32 = prev_c

        pooled, model_ms = self.host.timed(run)
        obs = self.host.deferred_values(
            {
                "processed_images": 1,
                "feature_elements": int(pooled.size),
                "pooler_output_shape": [1, int(pooled.size)],
                "pooling": "spatial_mean",
                "normalization": "layer_norm",
            },
            {"pooler_output": pooled},
        )
        return self.host.invocation(obs, model_ms)
