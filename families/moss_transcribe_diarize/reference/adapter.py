# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The checkpoint's speech-to-text and diarization reference pipeline."""

from pathlib import Path
from typing import Any, Mapping

PROMPT = (
    "请将音频转写为文本，每一段需以起始时间戳和说话人编号"
    "（[S01]、[S02]、[S03]…）开头，正文为对应的语音内容，"
    "并在段末标注结束时间戳，以清晰标明该段语音范围。"
)
SAMPLE_RATE = 16000


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import AutoModelForCausalLM, AutoProcessor

        self.spec, self.host = spec, host
        self.processor = AutoProcessor.from_pretrained(spec.model, **spec.pretrained_kwargs())
        model = AutoModelForCausalLM.from_pretrained(
            spec.model, attn_implementation="sdpa", device_map=spec.device_map, **spec.model_kwargs())
        self.model = host.maybe_compile(model.eval(), spec)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        path = str(self.host.required(request, "audio_path"))
        audio = self.host.load_audio(path, SAMPLE_RATE)
        messages = [{"role": "user", "content": [{"type": "audio", "audio": "input"},
                                                 {"type": "text", "text": PROMPT}]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(
            text=text, audio=[audio], audio_kwargs={"device": self.spec.device}, return_tensors="pt",
        ).to(self.spec.device)
        prefix = inputs["input_ids"].shape[1]
        limit = int(request.get("max_new_tokens", 128))
        output, model_ms = self.host.timed(lambda: self.model.generate(
            **inputs, max_new_tokens=limit, do_sample=False))
        ids = output[0, prefix:].tolist()
        text = self.processor.tokenizer.decode(ids, skip_special_tokens=True).strip()
        seconds = len(audio) / SAMPLE_RATE
        return self.host.invocation(
            {"text": text, "token_ids": ids, "output_tokens": len(ids), "input_audio_seconds": seconds},
            model_ms, realtime_factor=seconds / (model_ms / 1000.0))
