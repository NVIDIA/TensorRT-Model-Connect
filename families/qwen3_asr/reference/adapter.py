# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Official Qwen3-ASR transcription processor, generation, and decoding."""

from pathlib import Path
from typing import Any, Mapping


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration

        self.spec, self.host = spec, host
        self.processor = AutoProcessor.from_pretrained(spec.model, **spec.pretrained_kwargs())
        self.model = host.maybe_compile(Qwen3ASRForConditionalGeneration.from_pretrained(
            spec.model, device_map=spec.device_map, **spec.model_kwargs()).eval(), spec)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        sample_rate = self.processor.feature_extractor.sampling_rate
        audio = self.host.load_audio(str(self.host.required(request, "audio_path")), sample_rate)
        language = request.get("language") or request.get("source_language")
        inputs = self.processor.apply_transcription_request(audio, language=language).to(self.spec.device)
        inputs["input_features"] = inputs["input_features"].to(self.spec.dtype)
        prefix = inputs["input_ids"].shape[1]
        budget = int(request.get("max_new_tokens", 128))
        output, model_ms = self.host.timed(
            lambda: self.model.generate(**inputs, max_new_tokens=budget, do_sample=False))
        tokens = output[0, prefix:].tolist()
        eos = self.model.generation_config.eos_token_id
        stop = (eos,) if isinstance(eos, int) else tuple(eos or ())
        if tokens and tokens[-1] in stop:
            tokens.pop()
        text = self.processor.decode(tokens, return_format="transcription_only")
        return self.host.invocation({"text": text, "token_ids": tokens, "output_tokens": len(tokens),
                                     "input_audio_seconds": len(audio) / sample_rate}, model_ms)
