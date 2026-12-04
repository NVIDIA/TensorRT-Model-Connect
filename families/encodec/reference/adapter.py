# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""EnCodec 24 kHz's Transformers round-trip codec reference for ``codec_audio``
(``audio_codec``), matching families/encodec/tests/test_e2e.py."""

from pathlib import Path
from typing import Any, Mapping


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import EncodecFeatureExtractor, EncodecModel

        self.spec, self.host = spec, host
        self.processor = EncodecFeatureExtractor.from_pretrained(spec.model, **spec.pretrained_kwargs())
        self.model = host.maybe_compile(
            EncodecModel.from_pretrained(spec.model, **spec.model_kwargs())
            .to(spec.device, spec.dtype)
            .eval(),
            spec,
        )
        self.sample_rate = int(spec.options.get("sample_rate") or 24000)
        self.bandwidth = float(spec.options.get("bandwidth") or 6.0)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        waveform, rate = self.host.load_audio(str(self.host.required(request, "audio_path")))
        if waveform.ndim > 1:
            waveform = waveform.mean(axis=1)
        inputs = self.processor(waveform, sampling_rate=int(rate), return_tensors="pt")
        tensor = inputs["input_values"].to(self.spec.device, self.spec.dtype)

        def _roundtrip():
            encoded = self.model.encode(tensor, bandwidth=self.bandwidth)
            decoded = self.model.decode(encoded.audio_codes, encoded.audio_scales).audio_values[0, 0]
            return decoded.float(), int(encoded.audio_codes.shape[-2]), int(encoded.audio_codes.shape[-1])

        (audio, codebooks, frames), model_ms = self.host.timed(_roundtrip)
        observation = self.host.tensor_observation(audio, artifact_base)
        seconds = int(audio.shape[-1]) / self.sample_rate
        return self.host.invocation(
            {
                **observation,
                "sample_rate": self.sample_rate,
                "audio_seconds": seconds,
                "input_audio_seconds": float(len(waveform)) / float(rate),
                "codebooks": codebooks,
                "frames": frames,
            },
            model_ms,
            realtime_factor=seconds / (model_ms / 1000.0) if model_ms > 0 else None,
        )
