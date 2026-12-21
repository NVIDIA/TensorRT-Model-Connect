# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SeamlessM4T v2's Transformers model for ``translate`` (``text_translation``), as
tests/test_e2e.py runs it: sets ``tokenizer.src_lang``, calls ``SeamlessM4Tv2ForTextToText.generate``
with ``tgt_lang`` and greedy decoding, and strips the leading decoder-start and target-language tokens."""

from pathlib import Path
from typing import Any, Mapping


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import AutoTokenizer, SeamlessM4Tv2ForTextToText

        self.spec, self.host = spec, host
        self.tokenizer = AutoTokenizer.from_pretrained(spec.model, **spec.pretrained_kwargs())
        self.model = host.maybe_compile(SeamlessM4Tv2ForTextToText.from_pretrained(
            spec.model, **spec.model_kwargs(), attn_implementation="eager"
        ).to(spec.device, spec.dtype).eval(), spec)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        source_text = str(self.host.required(request, "source_text"))
        source_lang = str(request.get("source_language") or "eng")
        target_lang = str(request.get("target_language") or "fra")
        max_new_tokens = int(request.get("max_new_tokens", 64))

        self.tokenizer.src_lang = source_lang
        inputs = self.tokenizer(source_text, return_tensors="pt").to(self.spec.device)
        output, model_ms = self.host.timed(
            lambda: self.model.generate(
                **inputs, tgt_lang=target_lang, do_sample=False, max_new_tokens=max_new_tokens
            )
        )
        token_ids = output[0].tolist()
        if len(token_ids) >= 2 and token_ids[0] == self.model.config.decoder_start_token_id:
            token_ids = token_ids[2:]
        eos = getattr(self.model.generation_config, "eos_token_id", None)
        stops = set(eos if isinstance(eos, (list, tuple)) else [eos]) | {
            getattr(self.model.generation_config, "pad_token_id", None)
        }
        while token_ids and token_ids[-1] in stops:
            token_ids = token_ids[:-1]
        text = self.tokenizer.decode(token_ids, skip_special_tokens=True)
        return self.host.invocation(
            {"output_tokens": len(token_ids), "token_ids": token_ids, "text": text},
            model_ms,
            prompt_tokens=int(inputs["input_ids"].shape[1]),
        )
