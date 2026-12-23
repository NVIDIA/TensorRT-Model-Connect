# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native Transformers NeoMME reference for ``image_to_token_features`` (``extract_features``)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import NeoMMEModel, NeoMMEProcessor

        self.spec, self.host = spec, host
        self.processor = NeoMMEProcessor.from_pretrained(spec.model, **spec.pretrained_kwargs())
        raw = (
            NeoMMEModel.from_pretrained(
                spec.model, **spec.model_kwargs(), attn_implementation="eager"
            )
            .to(spec.device, spec.dtype)
            .eval()
        )
        self.model = host.maybe_compile(raw, spec)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        import torch

        image = self.host.load_image(str(self.host.required(request, "image_path"))).convert("RGB")
        inputs = self.processor(images=[image], return_tensors="pt")
        batch = {
            k: v.to(self.spec.device, dtype=self.spec.dtype)
            if v.is_floating_point()
            else v.to(self.spec.device)
            for k, v in inputs.items()
        }

        def run():
            with torch.inference_mode():
                return self.model(**batch).last_hidden_state.float()

        hidden, model_ms = self.host.timed(run)
        array = hidden.cpu().numpy()
        obs = self.host.deferred_values(
            {"last_hidden_state_shape": list(array.shape)},
            {"last_hidden_state": array},
        )
        return self.host.invocation(obs, model_ms)
