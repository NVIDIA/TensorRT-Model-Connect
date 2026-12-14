# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ViTMatte's Transformers matting reference for ``matte`` (``image_trimap_to_alpha``),
matching families/vitmatte/tests/test_e2e.py."""

from pathlib import Path
from typing import Any, Mapping

import numpy as np


def _default_trimap(height: int, width: int) -> Any:
    from PIL import Image

    states = np.ones((height, width), dtype=np.uint8)
    states[: height // 8, :] = 0
    states[(height * 3) // 8 : (height * 5) // 8, (width * 3) // 8 : (width * 5) // 8] = 2
    return Image.fromarray(np.array([0, 128, 255], dtype=np.uint8)[states])


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import VitMatteForImageMatting, VitMatteImageProcessor

        self.spec, self.host = spec, host
        self.processor = VitMatteImageProcessor.from_pretrained(spec.model, **spec.pretrained_kwargs())
        self.model = host.maybe_compile(VitMatteForImageMatting.from_pretrained(
            spec.model, **spec.model_kwargs()
        ).to(spec.device, spec.dtype).eval(), spec)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        image = self.host.load_image(str(self.host.required(request, "image_path")))
        if request.get("trimap_path"):
            trimap = self.host.load_image(str(request["trimap_path"])).convert("L")
        else:
            trimap = _default_trimap(image.height, image.width)
        inputs = self.processor(images=image, trimaps=trimap, return_tensors="pt")
        pixels = inputs["pixel_values"].to(self.spec.device, self.spec.dtype)
        alphas, model_ms = self.host.timed(lambda: self.model(pixel_values=pixels).alphas[0, 0].float())
        matte = alphas[: image.height, : image.width].cpu()
        return self.host.invocation({
            "matted_images": 1,
            "height": image.height,
            "width": image.width,
            "values": matte.flatten().tolist(),
        }, model_ms)
