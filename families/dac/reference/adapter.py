# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Descript Audio Codec 44.1 kHz's Transformers round-trip reference for ``codec_audio``
(``audio_codec``), matching families/dac/tests/test_e2e.py."""

from pathlib import Path
from typing import Any, Mapping


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import DacFeatureExtractor, DacModel

        self.spec, self.host = spec, host
        self.processor = DacFeatureExtractor.from_pretrained(spec.model, **spec.pretrained_kwargs())
        self.model = host.maybe_compile(
            DacModel.from_pretrained(spec.model, **spec.model_kwargs())
            .to(spec.device, spec.dtype)
            .eval(),
            spec,
        )
        self.sample_rate = int(spec.options.get("sample_rate") or 44100)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        waveform = self.host.load_audio(str(self.host.required(request, "audio_path")), self.sample_rate)
        inputs = self.processor(waveform, sampling_rate=self.sample_rate, return_tensors="pt")
        tensor = inputs["input_values"].to(self.spec.device, self.spec.dtype)
        n_samples = len(waveform)
        out, model_ms = self.host.timed(lambda: self.model(input_values=tensor, return_dict=True))
        audio = out.audio_values[0, :n_samples].float()
        codebooks = int(out.audio_codes.shape[-2])
        frames = int(out.audio_codes.shape[-1])
        observation = self.host.tensor_observation(audio, artifact_base)
        seconds = int(audio.shape[-1]) / self.sample_rate
        return self.host.invocation(
            {
                **observation,
                "sample_rate": self.sample_rate,
                "audio_seconds": seconds,
                "input_audio_seconds": float(n_samples) / float(self.sample_rate),
                "codebooks": codebooks,
                "frames": frames,
            },
            model_ms,
            realtime_factor=seconds / (model_ms / 1000.0) if model_ms > 0 else None,
        )
