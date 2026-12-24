# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Data2Vec Vision Transformers reference for ``extract_features`` (``image_to_token_features``)."""

from pathlib import Path
from typing import Any, Mapping


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import AutoImageProcessor, Data2VecVisionModel

        self.spec, self.host = spec, host
        self.processor = AutoImageProcessor.from_pretrained(spec.model, use_fast=False, **spec.pretrained_kwargs())
        self.model = host.maybe_compile(
            Data2VecVisionModel.from_pretrained(
                spec.model, **spec.model_kwargs(), device_map=spec.device_map
            ).eval(),
            spec,
        )

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        image = self.host.load_image(str(self.host.required(request, "image_path")))
        encoded = self.processor(images=image, return_tensors="pt")
        pixels = encoded["pixel_values"].to(self.spec.device, self.spec.dtype)
        output, model_ms = self.host.timed(lambda: self.model(pixel_values=pixels))
        hidden = output.last_hidden_state.detach().float().cpu().numpy()
        observation = {
            "processed_images": 1,
            "feature_elements": int(hidden.size),
            "last_hidden_state_shape": list(hidden.shape),
        }
        return self.host.invocation(
            self.host.deferred_values(observation, {"last_hidden_state": hidden}),
            model_ms,
        )
