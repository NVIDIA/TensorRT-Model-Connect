# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fun-ASR-Nano greedy transcription with its fixed frontend feature capacity."""

from pathlib import Path
from typing import Any, Mapping


def processor_language(language: str) -> str | None:
    """The HF processor selects automatic prompting by omitting the language."""
    return None if language in ("", "auto") else language


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import FunAsrNanoForConditionalGeneration, FunAsrNanoProcessor

        if spec.mode != "eager":
            raise ValueError("Fun-ASR-Nano qualification supports eager mode")
        self.spec, self.host = spec, host
        self.processor = FunAsrNanoProcessor.from_pretrained(spec.model, **spec.pretrained_kwargs())
        self.model = FunAsrNanoForConditionalGeneration.from_pretrained(
            spec.model, attn_implementation="eager", device_map=spec.device_map, **spec.model_kwargs()
        ).eval()

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        samples = self.host.load_audio(str(self.host.required(request, "audio_path")), 16000)
        if not 400 <= len(samples) <= 64000:
            raise self.host.Error("Fun-ASR-Nano requires 400 to 64000 samples at 16 kHz")
        inputs = self.processor.apply_transcription_request(
            samples,
            language=processor_language(request.get("language", "en")),
            audio_kwargs={"padding": "max_length", "max_length": 67},
            return_tensors="pt",
        )
        inputs.pop("num_audio_tokens", None)
        inputs = inputs.to(self.spec.device)
        inputs["input_features"] = inputs["input_features"].to(dtype=self.spec.dtype)
        prompt_tokens = inputs["input_ids"].shape[1]
        generated, model_ms = self.host.timed(
            lambda: self.model.generate(
                **inputs, do_sample=False, use_cache=True, max_new_tokens=int(request["max_new_tokens"])
            )
        )
        ids = generated[0, prompt_tokens:].tolist()
        return self.host.invocation(
            {"text": self.processor.decode(ids, skip_special_tokens=True), "token_ids": ids, "output_tokens": len(ids),
             "input_audio_seconds": len(samples) / 16000},
            model_ms,
        )
