# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""VideoMAE's Transformers reference for ``generate_image`` (``masked_video_text_to_video``),
matching families/videomae/tests/test_e2e.py."""

from pathlib import Path
from typing import Any, Mapping

import numpy as np


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import VideoMAEForPreTraining, VideoMAEImageProcessor

        self.spec, self.host = spec, host
        self.processor = VideoMAEImageProcessor.from_pretrained(spec.model, **spec.pretrained_kwargs())
        self.model = host.maybe_compile(VideoMAEForPreTraining.from_pretrained(
            spec.model, **spec.model_kwargs(), attn_implementation="eager"
        ).to(spec.device, spec.dtype).eval(), spec)
        cfg = self.model.config
        self.num_frames = int(getattr(cfg, "num_frames", 16))
        self.image_size = int(getattr(cfg, "image_size", 224))
        self.patch_size = int(getattr(cfg, "patch_size", 16))
        self.tubelet_size = int(getattr(cfg, "tubelet_size", 2))
        self.grid = self.image_size // self.patch_size
        self.tubelets = self.num_frames // self.tubelet_size

    def _tubes(self, request: Mapping[str, Any]) -> np.ndarray:
        mask = request.get("mask")
        if isinstance(mask, Mapping) and mask.get("kind") == "tube":
            pattern = np.zeros(self.grid * self.grid, dtype=bool)
            pattern[: int(float(mask.get("ratio", 0.9)) * self.grid * self.grid)] = True
            np.random.default_rng(int(mask.get("seed", 0))).shuffle(pattern)
            return np.tile(pattern, self.tubelets)
        top = int((mask or {}).get("top", self.image_size // 4)) // self.patch_size
        left = int((mask or {}).get("left", self.image_size // 4)) // self.patch_size
        height = int((mask or {}).get("height", self.image_size // 2)) // self.patch_size
        width = int((mask or {}).get("width", self.image_size // 2)) // self.patch_size
        pattern = np.zeros((self.grid, self.grid), dtype=bool)
        pattern[top: top + height, left: left + width] = True
        return np.tile(pattern.reshape(-1), self.tubelets)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        import torch
        from transformers.utils.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD

        if request.get("frame_paths"):
            frames = [
                np.asarray(self.host.load_image(str(p)).resize((self.image_size, self.image_size)), dtype=np.uint8)
                for p in request["frame_paths"]
            ]
        else:
            img = self.host.load_image(str(self.host.required(request, "image_path"))).resize(
                (self.image_size, self.image_size)
            )
            arr = np.asarray(img, dtype=np.uint8)
            frames = [arr] * int(request.get("num_frames", self.num_frames))
        pixel_values = self.processor(frames, return_tensors="pt")["pixel_values"].to(
            self.spec.device, self.spec.dtype
        )
        masked = torch.from_numpy(self._tubes(request)).to(self.spec.device)
        logits, model_ms = self.host.timed(
            lambda: self.model(pixel_values, bool_masked_pos=masked[None]).logits[0].float()
        )
        mean = torch.tensor(IMAGENET_DEFAULT_MEAN, device=pixel_values.device).view(1, 1, 3, 1, 1)
        std = torch.tensor(IMAGENET_DEFAULT_STD, device=pixel_values.device).view(1, 1, 3, 1, 1)
        unnorm = pixel_values.float() * std + mean
        patches = unnorm.view(
            1, self.tubelets, self.tubelet_size, 3, self.grid, self.patch_size, self.grid, self.patch_size
        ).permute(0, 1, 4, 6, 2, 5, 7, 3).reshape(self.tubelets * self.grid * self.grid, -1, 3)
        center = patches.mean(dim=-2, keepdim=True)
        scale = patches.var(dim=-2, unbiased=True, keepdim=True).sqrt() + 1e-6
        restored = patches.clone()
        restored[masked] = logits.view(int(masked.sum()), -1, 3) * scale[masked] + center[masked]
        video = (
            restored.clamp(0.0, 1.0)
            .view(1, self.tubelets, self.grid, self.grid, self.tubelet_size, self.patch_size, self.patch_size, 3)
            .permute(0, 1, 4, 2, 5, 3, 6, 7)
            .reshape(self.num_frames, self.image_size, self.image_size, 3)
            .cpu()
            .numpy()
            .astype(np.float32)
        )
        return self.host.invocation({
            **self.host.tensor_observation(video, artifact_base),
            "media_type": "video",
            "num_frames": int(video.shape[0]),
            "height": int(video.shape[1]),
            "width": int(video.shape[2]),
        }, model_ms)
