# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""I-JEPA's Transformers reference for ``extract_features``
(``image_to_token_and_pooled_features``), matching families/ijepa/tests/test_e2e.py."""

from pathlib import Path
from typing import Any, Mapping


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import AutoImageProcessor, AutoModel

        self.spec, self.host = spec, host
        self.processor = AutoImageProcessor.from_pretrained(spec.model, use_fast=False, **spec.pretrained_kwargs())
        self.model = host.maybe_compile(
            AutoModel.from_pretrained(spec.model, **spec.model_kwargs(), attn_implementation="eager")
            .to(spec.device, spec.dtype)
            .eval(),
            spec,
        )

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        image = self.host.load_image(str(self.host.required(request, "image_path")))
        pixels = self.processor(images=image, return_tensors="pt")["pixel_values"].to(
            self.spec.device, self.spec.dtype
        )
        output, model_ms = self.host.timed(lambda: self.model(pixel_values=pixels).last_hidden_state)
        hidden = output.detach().float().cpu().numpy()
        pooled = hidden.mean(axis=1)
        observation = {
            "processed_images": 1,
            "feature_elements": int(hidden.size + pooled.size),
            "last_hidden_state_shape": list(hidden.shape),
            "pooler_output_shape": list(pooled.shape),
        }
        return self.host.invocation(
            self.host.deferred_values(observation, {"last_hidden_state": hidden, "pooler_output": pooled}),
            model_ms,
        )
