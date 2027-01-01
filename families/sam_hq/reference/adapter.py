# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native Transformers SamHQModel vision-encoder spatial-feature reference for ``extract_features``."""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Any, Mapping

_TF32_LOCK = threading.Lock()


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import SamHQModel, SamImageProcessor

        self.spec, self.host = spec, host
        self.processor = SamImageProcessor.from_pretrained(spec.model, **spec.pretrained_kwargs())
        full = (
            SamHQModel.from_pretrained(
                spec.model, **spec.model_kwargs(), attn_implementation="eager"
            )
            .to(spec.device, spec.dtype)
            .eval()
        )
        self.vision_encoder = host.maybe_compile(full.vision_encoder, spec)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        import torch

        image = self.host.load_image(str(self.host.required(request, "image_path")))
        if image.width != image.height:
            raise self.host.Error("sam_hq requires square RGB images")

        def run():
            with _TF32_LOCK:
                prev_m = torch.backends.cuda.matmul.allow_tf32
                prev_c = torch.backends.cudnn.allow_tf32
                try:
                    if self.spec.precision == "fp32":
                        torch.backends.cuda.matmul.allow_tf32 = False
                        torch.backends.cudnn.allow_tf32 = False
                    inputs = self.processor(
                        images=image, return_tensors="pt", input_data_format="channels_last"
                    )
                    pixels = inputs["pixel_values"].to(device=self.spec.device, dtype=self.spec.dtype)
                    outputs = self.vision_encoder(pixels)
                    emb = outputs.last_hidden_state[0].float().cpu().numpy()
                    early = outputs.intermediate_embeddings[0].permute(0, 3, 1, 2)[0].float().cpu().numpy()
                    return emb, early, int(pixels.shape[-2]), int(pixels.shape[-1])
                finally:
                    torch.backends.cuda.matmul.allow_tf32 = prev_m
                    torch.backends.cudnn.allow_tf32 = prev_c

        (emb, early, proc_h, proc_w), model_ms = self.host.timed(run)
        maps = [
            self.host.deferred_values(
                {
                    "name": "image_embeddings",
                    "shape": list(emb.shape),
                    "axes": ["channel", "y", "x"],
                    "stride_y": 16,
                    "stride_x": 16,
                },
                {"values": emb.reshape(-1)},
            ),
            self.host.deferred_values(
                {
                    "name": "early_features",
                    "shape": list(early.shape),
                    "axes": ["channel", "y", "x"],
                    "stride_y": 16,
                    "stride_x": 16,
                },
                {"values": early.reshape(-1)},
            ),
        ]
        obs = {
            "processed_images": 1,
            "feature_elements": int(emb.size + early.size),
            "processed_image_height": proc_h,
            "processed_image_width": proc_w,
            "maps": maps,
        }
        return self.host.invocation(obs, model_ms)
