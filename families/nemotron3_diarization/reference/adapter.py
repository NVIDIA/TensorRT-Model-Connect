# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Nemotron 3 Diarization's Transformers reference for ``diarize`` (``audio_to_timed_labels``),
matching families/nemotron3_diarization/tests/test_e2e.py."""

from pathlib import Path
from typing import Any, Mapping

SAMPLE_RATE = 16000


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import AutoModelForAudioFrameClassification, AutoProcessor

        self.spec, self.host = spec, host
        self.processor = AutoProcessor.from_pretrained(spec.model, **spec.pretrained_kwargs())
        self.model = host.maybe_compile(AutoModelForAudioFrameClassification.from_pretrained(
            spec.model, **spec.model_kwargs()
        ).to(spec.device, spec.dtype).eval(), spec)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        audio = self.host.load_audio(str(self.host.required(request, "audio_path")), SAMPLE_RATE)
        encoding = self.processor(audio, sampling_rate=SAMPLE_RATE)
        batch = {key: value.to(self.spec.device, self.spec.dtype) if value.is_floating_point()
                 else value.to(self.spec.device) for key, value in encoding.items()}
        logits, model_ms = self.host.timed(lambda: self.model(**batch).logits)
        mask = batch["attention_mask"]
        valid = int(mask[0].sum())
        frame_logits = logits[0, :valid].float().cpu()
        return self.host.invocation({
            "diarized_clips": 1,
            "values": frame_logits.flatten().tolist(),
            "shape": list(frame_logits.shape),
        }, model_ms)
