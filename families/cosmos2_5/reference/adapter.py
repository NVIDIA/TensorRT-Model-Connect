# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cosmos-Transfer2.5 Edge's Diffusers reference for ``generate_image``
(``video_text_to_video_edit``), matching families/cosmos2_5/tests/test_e2e.py."""

from pathlib import Path
from typing import Any, Mapping

import numpy as np


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        import torch
        from diffusers import AutoencoderKLWan, Cosmos2_5_TransferPipeline, CosmosControlNetModel

        self.spec, self.host, self.torch = spec, host, torch
        kwargs = {"revision": spec.revision} if spec.revision else {}
        control_rev = str(spec.options.get("controlnet_revision") or "")
        control_kwargs = {"revision": control_rev} if control_rev else {}
        controlnet = CosmosControlNetModel.from_pretrained(
            spec.model, torch_dtype=spec.dtype, **control_kwargs
        )
        vae = AutoencoderKLWan.from_pretrained(
            spec.model, subfolder="vae", torch_dtype=torch.float32, **kwargs
        )
        self.pipe = Cosmos2_5_TransferPipeline.from_pretrained(
            spec.model, controlnet=controlnet, vae=vae, torch_dtype=spec.dtype, **kwargs
        ).to(spec.device)
        self.pipe.set_progress_bar_config(disable=True)
        self.pipe.controlnet.register_forward_pre_hook(
            lambda _m, args, kw: (args, {**kw, "controls_latents": kw["controls_latents"].to(dtype=controlnet.dtype)}),
            with_kwargs=True,
        )
        self.frames = int(spec.options.get("num_frames") or 9)
        self.height = int(spec.options.get("height") or 0)
        self.width = int(spec.options.get("width") or 0)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        import cv2
        from PIL import Image

        prompt = str(self.host.required(request, "prompt"))
        if request.get("frame_paths"):
            pil_frames = [self.host.load_image(str(p)).convert("RGB") for p in request["frame_paths"]]
        else:
            img = self.host.load_image(str(self.host.required(request, "image_path"))).convert("RGB")
            pil_frames = [img] * int(request.get("num_frames") or self.frames)
        height = int(request.get("height") or self.height or pil_frames[0].height)
        width = int(request.get("width") or self.width or pil_frames[0].width)
        raw_frames = [
            np.asarray(frame.resize((width, height)) if frame.size != (width, height) else frame, dtype=np.uint8)
            for frame in pil_frames
        ]
        controls = [
            Image.fromarray(cv2.Canny(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), 100, 200)).convert("RGB")
            for frame in raw_frames
        ]
        seed = max(int(request.get("seed", 0)), 0)
        steps = int(request.get("num_steps") or 36)
        guidance = float(request.get("guidance_scale", 3.0))
        with self.torch.inference_mode():
            result, model_ms = self.host.timed(lambda: self.pipe(
                controls=controls,
                prompt=prompt,
                num_frames=len(raw_frames),
                num_frames_per_chunk=len(raw_frames),
                num_ar_conditional_frames=0,
                num_inference_steps=steps,
                guidance_scale=guidance,
                height=height,
                width=width,
                generator=self.torch.Generator("cpu").manual_seed(seed),
                output_type="np",
            ))
        video = np.asarray(result.frames[0], dtype=np.float32)
        return self.host.invocation({
            **self.host.tensor_observation(video, artifact_base),
            "media_type": "video",
            "num_frames": int(video.shape[0]),
            "height": int(video.shape[1]),
            "width": int(video.shape[2]),
        }, model_ms)
