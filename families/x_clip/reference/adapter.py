# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""X-CLIP's Transformers reference for ``video_relevance`` (``text_video_to_relevance``),
matching families/x_clip/tests/test_e2e.py."""

from pathlib import Path
from typing import Any, Mapping

import numpy as np


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import AutoTokenizer, XCLIPModel

        self.spec, self.host = spec, host
        self.tokenizer = AutoTokenizer.from_pretrained(spec.model, **spec.pretrained_kwargs())
        self.model = host.maybe_compile(XCLIPModel.from_pretrained(
            spec.model, **spec.model_kwargs(), attn_implementation="eager"
        ).to(spec.device, spec.dtype).eval(), spec)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        import torch

        if request.get("frame_paths"):
            frames = [np.asarray(self.host.load_image(str(p)), dtype=np.float32) for p in request["frame_paths"]]
            clip = np.stack(frames, axis=0)
        else:
            image = np.asarray(self.host.load_image(str(self.host.required(request, "image_path"))), dtype=np.float32)
            count = int(request.get("num_frames", 32))
            clip = np.repeat(image[None], count, axis=0)
        queries = [str(q) for q in (request.get("queries") or self.host.required(request, "candidates"))]
        mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32)
        std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32)
        pixels = ((torch.from_numpy(clip) / 255.0 - mean) / std).permute(0, 3, 1, 2).unsqueeze(0)
        pixels = pixels.to(self.spec.device, self.spec.dtype)
        tokens = self.tokenizer(
            queries, return_tensors="pt", padding=True, truncation=True, max_length=77
        ).to(self.spec.device)
        scores, model_ms = self.host.timed(
            lambda: self.model(pixel_values=pixels, **tokens).logits_per_video[0].float())
        values = scores.cpu().tolist()
        return self.host.invocation({
            "scored_pairs": len(values),
            "scores": values,
            "queries": queries,
            "top_class": max(range(len(values)), key=values.__getitem__),
        }, model_ms)
