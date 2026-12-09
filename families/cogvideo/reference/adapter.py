# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CogVideoX-2B's Diffusers reference for ``generate_image`` (``text_to_video``),
matching families/cogvideo/tests/test_e2e.py."""

from pathlib import Path
from typing import Any, Mapping

import numpy as np


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        import torch
        from diffusers import CogVideoXDDIMScheduler, CogVideoXPipeline

        self.spec, self.host, self.torch = spec, host, torch
        kwargs = {"revision": spec.revision} if spec.revision else {}
        self.pipe = CogVideoXPipeline.from_pretrained(spec.model, torch_dtype=spec.dtype, **kwargs)
        self.pipe.scheduler = CogVideoXDDIMScheduler.from_config(
            self.pipe.scheduler.config, timestep_spacing="trailing"
        )
        self.pipe = self.pipe.to(spec.device)
        self.pipe.set_progress_bar_config(disable=True)
        host.maybe_compile(self.pipe.transformer, spec)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        prompt = str(self.host.required(request, "prompt"))
        height = int(request.get("height") or 480)
        width = int(request.get("width") or 720)
        num_frames = int(request.get("num_frames") or 49)
        steps = int(request.get("num_steps") or 25)
        guidance = float(request.get("guidance_scale", 6.0))
        seed = max(int(request.get("seed", 0)), 0)
        kwargs: dict[str, Any] = {
            "prompt": prompt,
            "height": height,
            "width": width,
            "num_frames": num_frames,
            "num_inference_steps": steps,
            "guidance_scale": guidance,
            "generator": self.torch.Generator("cpu").manual_seed(seed),
            "output_type": "np",
        }
        if request.get("negative_prompt"):
            kwargs["negative_prompt"] = str(request["negative_prompt"])
        result, model_ms = self.host.timed(lambda: self.pipe(**kwargs))
        video = np.asarray(result.frames[0], dtype=np.float32)
        return self.host.invocation({
            **self.host.tensor_observation(video, artifact_base),
            "media_type": "video",
            "num_frames": int(video.shape[0]),
            "height": int(video.shape[1]),
            "width": int(video.shape[2]),
        }, model_ms)
