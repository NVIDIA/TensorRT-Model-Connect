# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bailing Hybrid generation using the checkpoint's official reference."""

from pathlib import Path
from typing import Any, Mapping


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.spec, self.host = spec, host
        self.tokenizer = AutoTokenizer.from_pretrained(spec.model, **spec.pretrained_kwargs())
        self.model = host.maybe_compile(AutoModelForCausalLM.from_pretrained(
            spec.model, device_map=spec.device_map, attn_implementation="eager", **spec.model_kwargs()).eval(), spec)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        prompt = str(self.host.required(request, "prompt"))
        # The upstream model takes input IDs and attention masks, not token type IDs.
        inputs = self.tokenizer(prompt, return_tensors="pt", return_token_type_ids=False).to(self.spec.device)
        prefix = inputs["input_ids"].shape[1]
        budget = int(request.get("max_new_tokens", 64))
        output, model_ms = self.host.timed(
            lambda: self.model.generate(**inputs, max_new_tokens=budget, do_sample=False))
        ids = output[0, prefix:].tolist()
        text = self.tokenizer.decode(ids, skip_special_tokens=True)
        return self.host.invocation({"text": text, "token_ids": ids, "output_tokens": len(ids)}, model_ms)
