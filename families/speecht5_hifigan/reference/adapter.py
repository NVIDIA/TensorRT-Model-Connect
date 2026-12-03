# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SpeechT5 HiFi-GAN's Transformers vocoder reference for ``vocode``
(``spectrogram_to_audio``), matching families/speecht5_hifigan/tests/test_e2e.py."""

from pathlib import Path
from typing import Any, Mapping

import numpy as np

SAMPLE_RATE = 16000


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import SpeechT5HifiGan

        self.spec, self.host = spec, host
        self.model = host.maybe_compile(SpeechT5HifiGan.from_pretrained(
            spec.model, **spec.model_kwargs()
        ).to(spec.device, spec.dtype).eval(), spec)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        import torch

        frames = int(self.host.required(request, "frames"))
        mel_bins = int(request.get("mel_bins", 80))
        raw = self.host.load_bytes(str(self.host.required(request, "spectrogram_path")))
        spec_arr = np.frombuffer(raw, dtype="<f4").reshape(1, frames, mel_bins).copy()
        tensor = torch.from_numpy(spec_arr).to(self.spec.device, self.spec.dtype)
        audio, model_ms = self.host.timed(lambda: self.model(tensor).float().reshape(-1))
        observation = self.host.tensor_observation(audio, artifact_base)
        seconds = int(audio.shape[-1]) / SAMPLE_RATE
        return self.host.invocation(
            {**observation, "sample_rate": SAMPLE_RATE, "audio_seconds": seconds},
            model_ms,
            realtime_factor=seconds / (model_ms / 1000.0) if model_ms > 0 else None,
        )
