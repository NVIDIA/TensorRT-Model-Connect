# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Official Granite Speech transcription with its audio placeholder and fixed instruction."""

from pathlib import Path
from typing import Any, Mapping

from families.granite_speech.prompt import AUDIO_TOKEN, INSTRUCTION


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        self.spec, self.host = spec, host
        self.processor = AutoProcessor.from_pretrained(spec.model, **spec.pretrained_kwargs())
        self.tokenizer = self.processor.tokenizer
        self.prompt = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": AUDIO_TOKEN + INSTRUCTION}],
            tokenize=False, add_generation_prompt=True,
        )
        self.model = host.maybe_compile(AutoModelForSpeechSeq2Seq.from_pretrained(
            spec.model, device_map=spec.device_map, **spec.model_kwargs()).eval(), spec)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        import torch

        audio = self.host.load_audio(str(self.host.required(request, "audio_path")), 16000)
        inputs = self.processor(self.prompt, torch.from_numpy(audio)[None], device="cpu", return_tensors="pt")
        inputs = {key: value.to(self.spec.device, self.spec.dtype) if value.is_floating_point()
                  else value.to(self.spec.device) for key, value in inputs.items()}
        prompt_tokens = inputs["input_ids"].shape[1]
        limit = int(request.get("max_new_tokens", 200))
        output, model_ms = self.host.timed(
            lambda: self.model.generate(**inputs, max_new_tokens=limit, do_sample=False, num_beams=1))
        ids = output[0, prompt_tokens:].tolist()
        text = self.tokenizer.decode(ids, skip_special_tokens=True)
        return self.host.invocation({"text": text, "token_ids": ids, "output_tokens": len(ids),
                                     "input_audio_seconds": len(audio) / 16000}, model_ms)
