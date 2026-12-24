# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""PP-LCNet 4-class document orientation reference for ``classify`` (``image_to_class_scores``)."""

from pathlib import Path
from typing import Any, Mapping


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import AutoImageProcessor, AutoModelForImageClassification

        self.spec, self.host = spec, host
        self.processor = AutoImageProcessor.from_pretrained(spec.model, **spec.pretrained_kwargs())
        self.model = host.maybe_compile(
            AutoModelForImageClassification.from_pretrained(
                spec.model, **spec.model_kwargs(), device_map=spec.device_map
            ).eval(),
            spec,
        )

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        image = self.host.load_image(str(self.host.required(request, "image_path")))
        inputs = self.processor(images=image, return_tensors="pt")
        inputs = {
            k: (v.to(self.spec.device, self.spec.dtype) if v.is_floating_point() else v.to(self.spec.device))
            if hasattr(v, "to")
            else v
            for k, v in inputs.items()
        }

        def forward() -> Any:
            outputs = self.model(**inputs)
            raw = getattr(outputs, "logits", None)
            if raw is None:
                raw = getattr(outputs, "last_hidden_state", None)
            if raw is None:
                raise self.host.Error(f"{type(outputs).__name__} exposes neither logits nor last_hidden_state")
            return raw.float()

        logits, model_ms = self.host.timed(forward)
        observation = {
            **self.host.tensor_observation(logits, artifact_base),
            "score_kind": "logit",
            "scores": logits[0].tolist(),
        }
        return self.host.invocation(observation, model_ms)
