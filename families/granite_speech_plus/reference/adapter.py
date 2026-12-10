# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Granite Speech Plus greedy transcription with the checkpoint's audio prompt."""

from pathlib import Path
from typing import Any, Mapping


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import GraniteSpeechPlusForConditionalGeneration, GraniteSpeechProcessor

        if spec.mode != "eager":
            raise ValueError("Granite Speech Plus qualification supports eager mode")
        self.spec, self.host = spec, host
        self.processor = GraniteSpeechProcessor.from_pretrained(spec.model, **spec.pretrained_kwargs())
        self.prompt = self.processor.apply_chat_template(
            [{"role": "user", "content": "<|audio|>can you transcribe the speech into a written format?"}],
            tokenize=False,
            add_generation_prompt=True,
        )
        self.model = GraniteSpeechPlusForConditionalGeneration.from_pretrained(
            spec.model, attn_implementation="eager", device_map=spec.device_map, **spec.model_kwargs()
        ).eval()

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        import torch

        samples = self.host.load_audio(str(self.host.required(request, "audio_path")), 16000)
        if len(samples) != 66560:
            raise self.host.Error("Granite Speech Plus requires exactly 66560 samples at 16 kHz")
        inputs = self.processor(
            text=self.prompt, audio=torch.from_numpy(samples), sampling_rate=16000, return_tensors="pt",
        ).to(self.spec.device)
        inputs["input_features"] = inputs["input_features"].to(dtype=self.spec.dtype)
        prompt_tokens = inputs["input_ids"].shape[1]
        generated, model_ms = self.host.timed(
            lambda: self.model.generate(
                **inputs, do_sample=False, use_cache=True, max_new_tokens=int(request["max_new_tokens"])
            )
        )
        ids = generated[0, prompt_tokens:].tolist()
        return self.host.invocation(
            {"text": self.processor.tokenizer.decode(ids, skip_special_tokens=True), "token_ids": ids,
             "output_tokens": len(ids), "input_audio_seconds": len(samples) / 16000},
            model_ms,
        )
