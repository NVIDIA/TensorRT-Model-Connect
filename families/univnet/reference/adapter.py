# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""UnivNet Transformers vocoder reference for ``vocode`` (``spectrogram_to_audio``)."""

from __future__ import annotations

from pathlib import Path
import secrets
import threading
from typing import Any, Mapping

import numpy as np

SAMPLE_RATE = 24000
MEL_BINS = 100
HOP_LENGTH = 256
_TF32_LOCK = threading.Lock()


def gaussian_noise(frames: int, seed: int) -> np.ndarray:
    """Match families/univnet/runtime/plugin.cpp MT19937 Box-Muller noise bit-for-bit."""
    raw = np.random.RandomState(seed).randint(0, 2**32, (frames, 32, 2), dtype=np.uint32)
    uniforms = (raw.astype(np.float64) + 0.5) / 2**32
    radius = np.sqrt(-2.0 * np.log(uniforms[:, :, 0]))
    angle = 2.0 * np.pi * uniforms[:, :, 1]
    pairs = radius[:, :, None] * np.stack((np.cos(angle), np.sin(angle)), axis=-1)
    return pairs.reshape(frames, 64).astype(np.float32)


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import UnivNetModel

        self.spec, self.host = spec, host
        self.model = host.maybe_compile(
            UnivNetModel.from_pretrained(
                spec.model, use_safetensors=False, **spec.model_kwargs()
            )
            .to(spec.device, spec.dtype)
            .eval(),
            spec,
        )

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        import torch

        frames = int(self.host.required(request, "frames"))
        mel_bins = int(request.get("mel_bins", MEL_BINS))
        if mel_bins != MEL_BINS:
            raise self.host.Error(f"UnivNet expects mel_bins={MEL_BINS}, got {mel_bins}")
        raw_seed = request.get("seed")
        if raw_seed is None:
            seed = secrets.randbits(32)
        else:
            seed = int(raw_seed)
            if not (0 <= seed <= 0xFFFFFFFF):
                raise self.host.Error(f"UnivNet seed out of uint32 range: {seed}")
        raw = self.host.load_bytes(str(self.host.required(request, "spectrogram_path")))
        spec_arr = np.frombuffer(raw, dtype="<f4").reshape(1, frames, mel_bins).copy()
        noise_arr = gaussian_noise(frames, seed)[None, :, :]
        mel_cpu = torch.from_numpy(spec_arr)
        noise_cpu = torch.from_numpy(noise_arr)

        def run():
            with _TF32_LOCK:
                prev_matmul = torch.backends.cuda.matmul.allow_tf32
                prev_cudnn = torch.backends.cudnn.allow_tf32
                try:
                    if self.spec.precision == "fp32":
                        torch.backends.cuda.matmul.allow_tf32 = False
                        torch.backends.cudnn.allow_tf32 = False
                    mel = mel_cpu.to(device=self.spec.device, dtype=self.spec.dtype)
                    noise = noise_cpu.to(device=self.spec.device, dtype=self.spec.dtype)
                    return self.model(input_features=mel, noise_sequence=noise).waveforms.float().reshape(-1)
                finally:
                    torch.backends.cuda.matmul.allow_tf32 = prev_matmul
                    torch.backends.cudnn.allow_tf32 = prev_cudnn

        audio, model_ms = self.host.timed(run)
        observation = self.host.tensor_observation(audio, artifact_base)
        seconds = int(audio.shape[-1]) / SAMPLE_RATE
        return self.host.invocation(
            {**observation, "sample_rate": SAMPLE_RATE, "audio_seconds": seconds},
            model_ms,
            realtime_factor=seconds / (model_ms / 1000.0) if model_ms > 0 else None,
        )
