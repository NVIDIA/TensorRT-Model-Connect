# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Kimi Linear Transformers 4.57.1 reference adapter (patches auto_docstring PEP 604 formatting bug)."""

from pathlib import Path
from typing import Any, Mapping
from unittest.mock import patch


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.spec, self.host = spec, host
        pretrained = spec.pretrained_kwargs()
        self.tokenizer = AutoTokenizer.from_pretrained(spec.model, **pretrained)

        def _noop_docstring(obj=None, **kwargs):
            return obj if obj is not None else lambda value: value

        with patch("transformers.utils.auto_docstring", _noop_docstring):
            raw = AutoModelForCausalLM.from_pretrained(
                spec.model,
                attn_implementation="eager",
                device_map=spec.device_map,
                **spec.model_kwargs(),
            ).eval()
        raw.set_attn_implementation("eager")
        self.model = host.maybe_compile(raw, spec)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        prompt = str(self.host.required(request, "prompt"))
        inputs = self.tokenizer(prompt, return_tensors="pt", return_token_type_ids=False).to(self.spec.device)
        limit = int(request.get("max_new_tokens", 16))
        prefix = int(inputs["input_ids"].shape[1])
        output, model_ms = self.host.timed(
            lambda: self.model.generate(**inputs, do_sample=False, use_cache=False, max_new_tokens=limit)
        )
        ids = output[0, prefix:].tolist()
        text = self.tokenizer.decode(ids, skip_special_tokens=True)
        return self.host.invocation({"text": text, "token_ids": ids, "output_tokens": len(ids)}, model_ms)
