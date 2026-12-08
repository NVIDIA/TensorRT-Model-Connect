# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FSMT translation using its checkpoint's beam search configuration."""

from pathlib import Path
from typing import Any, Mapping


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import AutoTokenizer, FSMTForConditionalGeneration

        self.spec, self.host = spec, host
        self.tokenizer = AutoTokenizer.from_pretrained(spec.model, **spec.pretrained_kwargs())
        self.model = FSMTForConditionalGeneration.from_pretrained(
            spec.model, device_map=spec.device_map, **spec.model_kwargs()
        ).eval()

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        prompt = str(self.host.required(request, "prompt"))
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.spec.device)
        output, model_ms = self.host.timed(
            lambda: self.model.generate(**inputs, max_new_tokens=int(request["max_new_tokens"]))
        )
        # The first token is the decoder start. The runtime includes the generated EOS.
        ids = output[0, 1:].tolist()
        return self.host.invocation(
            {"text": self.tokenizer.decode(ids, skip_special_tokens=True), "token_ids": ids, "output_tokens": len(ids)},
            model_ms, prompt_tokens=int(inputs["input_ids"].shape[1]),
        )
