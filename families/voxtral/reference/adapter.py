# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Official Voxtral transcription through its transcription request processor."""

from pathlib import Path
from typing import Any, Mapping

import soundfile


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import VoxtralForConditionalGeneration, VoxtralProcessor

        self.spec, self.host = spec, host
        self.processor = VoxtralProcessor.from_pretrained(spec.model, **spec.pretrained_kwargs())
        model = VoxtralForConditionalGeneration.from_pretrained(
            spec.model, device_map=spec.device_map, **spec.model_kwargs())
        self.model = host.maybe_compile(model.eval(), spec)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        audio_path = str(self.host.required(request, "audio_path"))
        language = request.get("language") or request.get("source_language")
        inputs = self.processor.apply_transcription_request(
            audio=audio_path, model_id=self.spec.model, language=language).to(self.spec.device)
        limit = int(request.get("max_new_tokens", 128))
        output, model_ms = self.host.timed(lambda: self.model.generate(
            **inputs, max_new_tokens=limit, do_sample=False, num_beams=1))
        prompt_length = inputs["input_ids"].shape[1]
        generated = output[:, prompt_length:]
        text = self.processor.batch_decode(generated, skip_special_tokens=True)[0]
        seconds = soundfile.info(audio_path).duration
        return self.host.invocation(
            {"text": text, "output_tokens": generated.shape[1], "input_audio_seconds": seconds},
            model_ms, realtime_factor=seconds / (model_ms / 1000.0))
