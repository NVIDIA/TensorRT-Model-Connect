# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ACE-Step XL Turbo official Diffusers reference adapter for ``generate_audio`` (``text_to_audio``),
sharing the SplitMix64/Box-Muller seed contract and stereo output with families/ace_step/tests/test_e2e.py."""

from __future__ import annotations

import math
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


def _noise(seed: int) -> np.ndarray:
    """Deterministic SplitMix64/Box-Muller latents matching TRTMC's ACE-Step seed contract."""
    modulus = (1 << 64) - 1

    def uniform() -> float:
        nonlocal seed
        seed = (seed + 0x9E3779B97F4A7C15) & modulus
        z = ((seed ^ (seed >> 30)) * 0xBF58476D1CE4E5B9) & modulus
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & modulus
        return (((z ^ (z >> 31)) >> 32) + 0.5) * 2.0**-32

    values = np.empty(750 * 64, dtype=np.float32)
    for idx in range(0, len(values), 2):
        radius = math.sqrt(-2.0 * math.log(uniform()))
        angle = math.tau * uniform()
        values[idx : idx + 2] = radius * math.cos(angle), radius * math.sin(angle)
    return values.reshape(1, 750, 64)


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
        raw_seed = request.get("seed", 42)
        if (
            isinstance(raw_seed, bool)
            or not isinstance(raw_seed, int)
            or not (0 <= raw_seed <= (1 << 64) - 1)
        ):
            raise self.host.Error(f"seed must be an integer in [0, 2^64-1], got {raw_seed!r}")
        raw_duration = request.get("duration_s", 30.0)
        if isinstance(raw_duration, bool) or not isinstance(raw_duration, (int, float)):
            raise self.host.Error(
                f"duration_s must be a finite number in (0, 240], got {raw_duration!r}"
            )
        duration = float(raw_duration)
        if not math.isfinite(duration) or not (0.0 < duration <= 240.0):
            raise self.host.Error(
                f"duration_s must be a finite number in (0, 240], got {raw_duration!r}"
            )
        raw_steps = request.get("num_steps", 8)
        if (
            isinstance(raw_steps, bool)
            or not isinstance(raw_steps, int)
            or not (1 <= raw_steps <= 200)
        ):
            raise self.host.Error(f"num_steps must be an integer in [1, 200], got {raw_steps!r}")
        raw_guidance = request.get("guidance_scale", 1.0)
        if isinstance(raw_guidance, bool) or not isinstance(raw_guidance, (int, float)):
            raise self.host.Error(
                f"guidance_scale must be a finite number in [0, 50], got {raw_guidance!r}"
            )
        guidance = float(raw_guidance)
        if not math.isfinite(guidance) or not (0.0 <= guidance <= 50.0):
            raise self.host.Error(
                f"guidance_scale must be a finite number in [0, 50], got {raw_guidance!r}"
            )

        latents = torch.from_numpy(_noise(raw_seed)).to(
            device=self.spec.device, dtype=self.spec.dtype
        )

        def run() -> np.ndarray:
            with torch.inference_mode():
                result = self.pipe(
                    prompt=prompt,
                    lyrics="",
                    audio_duration=duration,
                    num_inference_steps=raw_steps,
                    guidance_scale=guidance,
                    shift=3.0,
                    latents=latents,
                )
            # Preserve stereo layout (samples, channels) to match the TRTMC worker and E2E validator.
            waveform = result.audios[0].transpose(0, 1).float().cpu().numpy()
            return np.asarray(waveform, dtype=np.float32)

        samples, model_ms = self.host.timed(run)
        observation = self.host.tensor_observation(samples, artifact_base)
        seconds = int(samples.shape[0]) / float(SAMPLE_RATE)
        return self.host.invocation(
            {
                **observation,
                "sample_rate": SAMPLE_RATE,
                "channels": int(samples.shape[1]) if samples.ndim == 2 else 1,
                "audio_seconds": seconds,
            },
            model_ms,
            realtime_factor=seconds / (model_ms / 1000.0) if model_ms > 0 else None,
        )
