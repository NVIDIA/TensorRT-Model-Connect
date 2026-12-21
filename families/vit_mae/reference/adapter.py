# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ViT-MAE's Transformers masked encoder reference for ``extract_features``
(``image_to_token_features``), matching families/vit_mae/tests/test_e2e.py."""

from pathlib import Path
from typing import Any, Mapping

import numpy as np


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import AutoImageProcessor, ViTMAEModel

        self.spec, self.host = spec, host
        self.processor = AutoImageProcessor.from_pretrained(spec.model, use_fast=False, **spec.pretrained_kwargs())
        self.model = host.maybe_compile(
            ViTMAEModel.from_pretrained(spec.model, **spec.model_kwargs(), attn_implementation="eager")
            .to(spec.device, spec.dtype)
            .eval(),
            spec,
        )
        self.patches = (int(self.model.config.image_size) // int(self.model.config.patch_size)) ** 2

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        import torch

        image = self.host.load_image(str(self.host.required(request, "image_path")))
        seed = int(request.get("mask_seed", 0))
        scores = np.random.RandomState(seed).randint(0, 2**32, size=self.patches, dtype=np.uint32)
        order = np.argsort(scores, kind="stable")
        ranks = np.argsort(order).astype(np.float32)
        pixels = self.processor(images=image, return_tensors="pt")["pixel_values"].to(
            self.spec.device, self.spec.dtype
        )
        noise = torch.from_numpy(ranks[None]).to(self.spec.device)
        output, model_ms = self.host.timed(lambda: self.model(pixels, noise=noise).last_hidden_state)
        hidden = output.detach().float().cpu().numpy()
        return self.host.invocation(
            self.host.deferred_values({
                "processed_images": 1,
                "feature_elements": int(hidden.size),
                "last_hidden_state_shape": list(hidden.shape),
            }, {"last_hidden_state": hidden}),
            model_ms,
        )
