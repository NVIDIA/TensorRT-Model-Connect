# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native Transformers Swin2SR pipeline for super-resolution qualification."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import Swin2SRForImageSuperResolution, Swin2SRImageProcessor

        self.spec, self.host = spec, host
        self.processor = Swin2SRImageProcessor.from_pretrained(spec.model, **spec.pretrained_kwargs())
        model = Swin2SRForImageSuperResolution.from_pretrained(
            spec.model, **spec.model_kwargs(), device_map=spec.device_map,
        ).to(spec.device, spec.dtype).eval()
        self.model = host.maybe_compile(model, spec)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        if request.get("prompt"):
            raise self.host.Error("swin2sr requires an empty prompt")
        image = self.host.load_image(str(self.host.required(request, "image_path")))
        inputs = self.processor(image, return_tensors="pt")
        inputs = {
            key: value.to(self.spec.device, self.spec.dtype) if value.is_floating_point() else value.to(self.spec.device)
            for key, value in inputs.items()
        }
        height, width = image.height * 2, image.width * 2

        def run():
            import torch

            cropped = self.model(**inputs).reconstruction[0, :, :height, :width]
            if not torch.isfinite(cropped).all():
                raise RuntimeError("swin2sr native reconstruction contains non-finite values")
            return cropped.clamp(0.0, 1.0).permute(1, 2, 0)

        pixels, model_ms = self.host.timed(run)
        return self.host.invocation(self.host.tensor_observation(pixels, artifact_base), model_ms)
