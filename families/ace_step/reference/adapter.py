# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ACE-Step XL Turbo official Diffusers reference adapter for ``generate_audio`` (``text_to_audio``),
matching families/ace_step/tests/test_e2e.py."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np

SAMPLE_RATE = 48000


def _checkpoint_dir(spec: Any) -> Path:
    path = Path(spec.model)
    if path.is_dir():
        return path
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id=spec.model, revision=spec.revision))


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        import torch
        from diffusers import AceStepPipeline

        self.spec, self.host, self.torch = spec, host, torch
        root = _checkpoint_dir(spec)
        self.pipe = AceStepPipeline.from_pretrained(
            root, local_files_only=True, dtype=spec.dtype
        ).to(spec.device)
        self.pipe.set_progress_bar_config(disable=True)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        torch = self.torch
        prompt = str(self.host.required(request, "prompt"))
        seed = max(int(request.get("seed", 42)), 0)
        duration = float(request.get("duration_s") or 30.0)
        steps = int(request.get("num_steps") or 8)
        guidance = float(request.get("guidance_scale", 1.0))

        def run() -> np.ndarray:
            generator = torch.Generator(self.spec.device).manual_seed(seed)
            with torch.inference_mode():
                result = self.pipe(
                    prompt=prompt,
                    lyrics="",
                    audio_duration=duration,
                    num_inference_steps=steps,
                    guidance_scale=guidance,
                    shift=3.0,
                    generator=generator,
                )
            audio = result.audios[0].float().cpu().numpy()
            if audio.ndim == 2 and audio.shape[0] <= 2 and audio.shape[1] > audio.shape[0]:
                audio = audio.mean(axis=0)
            else:
                audio = audio.reshape(-1)
            return np.asarray(audio, dtype=np.float32)

        samples, model_ms = self.host.timed(run)
        observation = self.host.tensor_observation(samples, artifact_base)
        seconds = int(samples.shape[-1]) / float(SAMPLE_RATE)
        return self.host.invocation(
            {**observation, "sample_rate": SAMPLE_RATE, "audio_seconds": seconds},
            model_ms,
            realtime_factor=seconds / (model_ms / 1000.0) if model_ms > 0 else None,
        )
