# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""T5Gemma 2 FP32 greedy reference for ``generate`` (casts mixed-precision weights to float32)."""

from pathlib import Path
from typing import Any, Mapping


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        import torch
        from transformers import AutoTokenizer, T5Gemma2ForConditionalGeneration

        self.spec, self.host = spec, host
        self.tokenizer = AutoTokenizer.from_pretrained(spec.model, **spec.pretrained_kwargs())
        raw = T5Gemma2ForConditionalGeneration.from_pretrained(
            spec.model, **spec.model_kwargs(), attn_implementation="eager"
        ).eval()
        if spec.precision == "fp32":
            raw = raw.float()
        raw = raw.to(spec.device)
        self.model = host.maybe_compile(raw, spec)
        self.decoder_start_token_id = int(
            spec.options.get(
                "decoder_start_token_id",
                getattr(raw.config, "decoder_start_token_id", None) or getattr(raw.config, "bos_token_id", 2) or 2,
            )
        )
        self._torch = torch

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        prompt = str(self.host.required(request, "prompt"))
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.spec.device)
        limit = int(request.get("max_new_tokens", 16))
        output, model_ms = self.host.timed(
            lambda: self.model.generate(
                **inputs,
                do_sample=False,
                use_cache=False,
                decoder_start_token_id=self.decoder_start_token_id,
                max_new_tokens=limit,
            )
        )
        seq = output[0].tolist()
        ids = seq[1:] if seq and seq[0] == self.decoder_start_token_id else seq
        text = self.tokenizer.decode(ids, skip_special_tokens=True)
        return self.host.invocation({"text": text, "token_ids": ids, "output_tokens": len(ids)}, model_ms)
