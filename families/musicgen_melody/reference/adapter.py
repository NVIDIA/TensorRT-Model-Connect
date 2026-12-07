# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Transformers MusicGen Melody reference adapter for text-to-audio."""

from pathlib import Path
from typing import Any, Mapping


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import AutoTokenizer, MusicgenMelodyForConditionalGeneration

        self.spec, self.host = spec, host
        self.tokenizer = AutoTokenizer.from_pretrained(spec.model, **spec.pretrained_kwargs())
        self.model = MusicgenMelodyForConditionalGeneration.from_pretrained(
            spec.model,
            attn_implementation="eager",
            device_map=spec.device_map,
            **spec.model_kwargs(),
        ).eval()
        self.max_new_tokens = int(spec.options["max_new_tokens"])

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        prompt = str(self.host.required(request, "prompt"))
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.spec.device)
        waveform, model_ms = self.host.timed(
            lambda: self.model.generate(
                **inputs,
                do_sample=bool(request.get("do_sample", False)),
                guidance_scale=float(request.get("guidance_scale", 3.0)),
                max_new_tokens=self.max_new_tokens,
                use_cache=False,
            )
        )
        rate = self.model.config.audio_encoder.sampling_rate
        samples = waveform[0, 0]
        observation = self.host.tensor_observation(samples, artifact_base)
        return self.host.invocation(
            {
                **observation,
                "sample_rate": rate,
                "audio_seconds": samples.numel() / rate,
            },
            model_ms,
        )
