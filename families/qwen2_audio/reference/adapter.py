# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qwen2-Audio's Transformers model for ``generate`` (``audio_text_to_text``), as
tests/test_e2e.py runs it: applies the checkpoint chat template with one audio clip and
user text prompt, runs Qwen2AudioForConditionalGeneration.generate, and decodes the new tokens."""

from pathlib import Path
from typing import Any, Mapping


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration

        self.spec, self.host = spec, host
        self.processor = AutoProcessor.from_pretrained(spec.model, **spec.pretrained_kwargs())
        self.model = host.maybe_compile(Qwen2AudioForConditionalGeneration.from_pretrained(
            spec.model, **spec.model_kwargs(), attn_implementation="eager"
        ).to(spec.device, spec.dtype).eval(), spec)
        self.sample_rate = int(getattr(self.processor.feature_extractor, "sampling_rate", 16000))

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        audio_path = str(self.host.required(request, "audio_path"))
        prompt = str(self.host.required(request, "prompt"))
        waveform = self.host.load_audio(audio_path, self.sample_rate)
        messages = [{
            "role": "user",
            "content": [{"type": "audio", "audio": Path(audio_path).name}, {"type": "text", "text": prompt}],
        }]
        rendered = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(
            text=rendered, audio=[waveform], sampling_rate=self.sample_rate, return_tensors="pt"
        )
        batch = {key: value.to(self.spec.device, self.spec.dtype) if value.is_floating_point()
                 else value.to(self.spec.device) for key, value in inputs.items()}
        max_new_tokens = int(request.get("max_new_tokens", 128))
        generated, model_ms = self.host.timed(
            lambda: self.model.generate(
                **batch, do_sample=False, repetition_penalty=1.0, max_new_tokens=max_new_tokens
            )
        )
        prompt_tokens = int(batch["input_ids"].shape[1])
        token_ids = generated[0, prompt_tokens:].tolist()
        eos = getattr(self.model.generation_config, "eos_token_id", None)
        stops = set(eos if isinstance(eos, (list, tuple)) else [eos])
        while token_ids and token_ids[-1] in stops:
            token_ids.pop()
        text = self.processor.tokenizer.decode(token_ids, skip_special_tokens=True)
        return self.host.invocation(
            {"text": text, "token_ids": token_ids, "output_tokens": len(token_ids)},
            model_ms,
            prompt_tokens=prompt_tokens,
        )
