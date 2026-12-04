# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Moonshine Streaming's Transformers model for ``transcribe`` (``speech_transcription``),
as tests/test_e2e.py runs it: pads waveform audio to ``max_samples`` (multiple of 80) into
``input_values`` and ``attention_mask`` rather than Whisper-style ``input_features``."""

from pathlib import Path
from typing import Any, Mapping


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        self.spec, self.host = spec, host
        self.processor = AutoProcessor.from_pretrained(spec.model, **spec.pretrained_kwargs())
        self.model = host.maybe_compile(AutoModelForSpeechSeq2Seq.from_pretrained(
            spec.model, **spec.model_kwargs(), attn_implementation="eager"
        ).to(spec.device, spec.dtype).eval(), spec)
        self.sample_rate = int(getattr(self.processor.feature_extractor, "sampling_rate", 16000))
        self.max_samples = int(spec.options.get("max_samples") or 384000)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        audio = self.host.load_audio(str(self.host.required(request, "audio_path")), self.sample_rate)
        seconds = len(audio) / self.sample_rate
        inputs = self.processor(
            audio=audio,
            sampling_rate=self.sample_rate,
            padding="max_length",
            max_length=self.max_samples,
            pad_to_multiple_of=80,
            return_tensors="pt",
            return_attention_mask=True,
        )
        batch = {key: value.to(self.spec.device, self.spec.dtype) if value.is_floating_point()
                 else value.to(self.spec.device) for key, value in inputs.items()}
        max_new_tokens = int(request.get("max_new_tokens", 128))
        generated, model_ms = self.host.timed(
            lambda: self.model.generate(**batch, do_sample=False, max_new_tokens=max_new_tokens))
        token_ids = generated[0].tolist()
        if token_ids and token_ids[0] == getattr(self.model.config, "decoder_start_token_id", None):
            token_ids = token_ids[1:]
        text = self.processor.batch_decode([token_ids], skip_special_tokens=True)[0]
        return self.host.invocation(
            {"text": text, "output_tokens": len(token_ids), "input_audio_seconds": seconds},
            model_ms,
            realtime_factor=seconds / (model_ms / 1000.0) if model_ms > 0 else None,
        )
