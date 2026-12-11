# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native Diffusers AuraFlowPipeline adapter with tied UMT5 embeddings and replayed initial latents."""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Any, Mapping

import numpy as np

from families.aura_flow.tests.reference import load_text_encoder

_STATE_LOCK = threading.Lock()


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        import torch
        from diffusers import AuraFlowPipeline
        from huggingface_hub import constants, snapshot_download

        self.spec, self.host, self.torch = spec, host, torch
        model_dir = Path(snapshot_download(
            spec.model, revision=spec.revision, local_files_only=constants.HF_HUB_OFFLINE,
        ))
        text_encoder = load_text_encoder(model_dir / "text_encoder").to(dtype=spec.dtype)
        pipe = AuraFlowPipeline.from_pretrained(
            str(model_dir),
            torch_dtype=spec.dtype,
            local_files_only=True,
            use_safetensors=True,
            text_encoder=text_encoder,
        ).to(spec.device)
        pipe.set_progress_bar_config(disable=True)
        host.maybe_compile(pipe.transformer, spec)
        self.pipe = pipe

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        torch = self.torch
        prompt = str(self.host.required(request, "prompt"))
        negative_prompt = str(request.get("negative_prompt", ""))
        height = int(self.host.required(request, "height"))
        width = int(self.host.required(request, "width"))
        steps = int(self.host.required(request, "num_steps"))
        guidance = float(self.host.required(request, "guidance_scale"))
        if height % 8 or width % 8:
            raise self.host.Error("AuraFlow image dimensions must be divisible by 8")
        shape = (1, 4, height // 8, width // 8)
        latents_path = str(self.host.required(request, "initial_latents_path"))
        raw = np.frombuffer(self.host.load_bytes(latents_path), dtype="<f4").copy()
        if raw.size != int(np.prod(shape)):
            raise self.host.Error(f"AuraFlow latents hold {raw.size} floats; expected {shape}")
        noise_cpu = torch.from_numpy(raw.reshape(shape))

        def run():
            with _STATE_LOCK:
                prev_matmul = torch.backends.cuda.matmul.allow_tf32
                prev_cudnn = torch.backends.cudnn.allow_tf32
                try:
                    if self.spec.precision == "fp32":
                        torch.backends.cuda.matmul.allow_tf32 = False
                        torch.backends.cudnn.allow_tf32 = False
                    latents = noise_cpu.to(device=self.spec.device, dtype=self.spec.dtype)
                    images = self.pipe(
                        prompt=prompt,
                        negative_prompt=negative_prompt,
                        height=height,
                        width=width,
                        num_inference_steps=steps,
                        guidance_scale=guidance,
                        latents=latents,
                        output_type="np",
                    ).images
                finally:
                    torch.backends.cuda.matmul.allow_tf32 = prev_matmul
                    torch.backends.cudnn.allow_tf32 = prev_cudnn
            pixels = np.asarray(images[0], dtype=np.float32)
            if not np.isfinite(pixels).all():
                raise RuntimeError("AuraFlow native pipeline returned non-finite pixels")
            return np.clip(pixels, 0.0, 1.0)

        pixels, model_ms = self.host.timed(run)
        return self.host.invocation(self.host.tensor_observation(pixels, artifact_base), model_ms)
