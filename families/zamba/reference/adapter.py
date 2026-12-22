# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Zamba pure-PyTorch reference for ``generate`` (disables optional mamba-ssm kernels)."""

from pathlib import Path
from typing import Any, Mapping


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import AutoConfig, AutoTokenizer, ZambaForCausalLM

        self.spec, self.host = spec, host
        pretrained = spec.pretrained_kwargs()
        self.tokenizer = AutoTokenizer.from_pretrained(spec.model, **pretrained)
        config = AutoConfig.from_pretrained(spec.model, **pretrained)
        config.use_mamba_kernels = False
        raw = ZambaForCausalLM.from_pretrained(
            spec.model,
            config=config,
            attn_implementation="eager",
            device_map=spec.device_map,
            **spec.model_kwargs(),
        ).eval()
        self.model = host.maybe_compile(raw, spec)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        prompt = str(self.host.required(request, "prompt"))
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.spec.device)
        limit = int(request.get("max_new_tokens", 16))
        prefix = int(inputs["input_ids"].shape[1])
        output, model_ms = self.host.timed(
            lambda: self.model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=limit,
                eos_token_id=self.model.config.eos_token_id,
                pad_token_id=self.model.config.pad_token_id,
            )
        )
        ids = output[0, prefix:].tolist()
        text = self.tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        return self.host.invocation({"text": text, "token_ids": ids, "output_tokens": len(ids)}, model_ms)
