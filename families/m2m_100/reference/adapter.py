# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""NLLB's original named-language tokenizer and greedy HF translation reference."""

from pathlib import Path
import re
from typing import Any, Mapping


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import AutoModelForSeq2SeqLM, NllbTokenizer

        self.spec, self.host = spec, host
        self.tokenizer = NllbTokenizer.from_pretrained(spec.model, **spec.pretrained_kwargs())
        self.languages = {
            token
            for token in self.tokenizer.all_special_tokens
            if re.fullmatch(r"[a-z]{3}_[A-Z][a-z]{3}", token)
        }
        model = (
            AutoModelForSeq2SeqLM.from_pretrained(spec.model, **spec.model_kwargs())
            .to(spec.device)
            .eval()
        )
        # Both catalog bundles use the family builder's default decoder profile.
        self.target_capacity = min(256, model.config.max_position_embeddings)
        self.model = host.maybe_compile(model, spec)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        source = self.host.required(request, "source_text")
        source_lang = request.get("source_language", "eng_Latn")
        target_lang = self.host.required(request, "target_language")
        limit = request.get("max_new_tokens", 128)
        if not isinstance(source, str):
            raise self.host.Error("NLLB source_text must be a string")
        for tag in (source_lang, target_lang):
            if not isinstance(tag, str) or tag not in self.languages:
                raise self.host.Error("unsupported NLLB source or target language")
        if type(limit) is not int or not -(2**31) <= limit < 2**31:
            raise self.host.Error("NLLB max_new_tokens must be a signed 32-bit integer")
        limit = min(limit if limit > 0 else 128, self.target_capacity)
        self.tokenizer.src_lang = source_lang
        target_id = self.tokenizer.convert_tokens_to_ids(target_lang)
        inputs = self.tokenizer(source, return_tensors="pt", truncation=True, max_length=128).to(
            self.spec.device
        )
        generated, elapsed = self.host.timed(
            lambda: self.model.generate(
                **inputs,
                forced_bos_token_id=target_id,
                do_sample=False,
                num_beams=1,
                max_new_tokens=limit,
            )
        )
        # Strip the initial decoder seed and the terminal EOS, retaining the
        # forced language token as part of the generated target.
        ids = generated[0, 1:].tolist()
        if ids and ids[-1] == self.tokenizer.eos_token_id:
            ids.pop()
        return self.host.invocation(
            {
                "output_tokens": len(ids),
                "token_ids": ids,
                "text": self.tokenizer.decode(ids, skip_special_tokens=True),
            },
            elapsed,
        )
