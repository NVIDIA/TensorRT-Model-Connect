# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ViViT's Transformers video classification reference for ``classify_video``
(``video_classification``), matching families/vivit/tests/test_e2e.py."""

from pathlib import Path
from typing import Any, Mapping

import numpy as np


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import VivitForVideoClassification, VivitImageProcessor

        self.spec, self.host = spec, host
        self.processor = VivitImageProcessor.from_pretrained(spec.model, **spec.pretrained_kwargs())
        self.model = host.maybe_compile(
            VivitForVideoClassification.from_pretrained(spec.model, **spec.model_kwargs())
            .to(spec.device, spec.dtype)
            .eval(),
            spec,
        )

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        if request.get("frame_paths"):
            clip = [np.asarray(self.host.load_image(str(p)), dtype=np.uint8) for p in request["frame_paths"]]
        else:
            img = np.asarray(self.host.load_image(str(self.host.required(request, "image_path"))), dtype=np.uint8)
            clip = [img] * int(request.get("num_frames") or 32)
        pixels = self.processor(clip, return_tensors="pt").pixel_values.to(self.spec.device, self.spec.dtype)
        logits, model_ms = self.host.timed(lambda: self.model(pixels).logits[0].float())
        arr = logits.cpu().numpy()
        top_class = int(arr.argmax())
        shifted = arr - float(arr.max())
        probs = np.exp(shifted)
        top_score = float(probs[top_class] / probs.sum())
        return self.host.invocation(
            self.host.deferred_values({
                "classified_videos": 1,
                "top_class": top_class,
                "top_score": top_score,
            }, {"logits": arr}),
            model_ms,
        )
