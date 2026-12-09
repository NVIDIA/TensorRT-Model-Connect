# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ESMC's Transformers masked LM for ``token_scores``, as tests/test_e2e.py runs it:
pads the tokenized protein sequence to the bundle's fixed window (``options.max_sequence_length``)
with its attention mask and returns vocabulary logits for every real token."""

from pathlib import Path
from typing import Any, Mapping


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import AutoModelForMaskedLM, AutoTokenizer

        self.spec, self.host = spec, host
        self.tokenizer = AutoTokenizer.from_pretrained(spec.model, **spec.pretrained_kwargs())
        self.model = host.maybe_compile(AutoModelForMaskedLM.from_pretrained(
            spec.model, **spec.model_kwargs()).to(spec.device, spec.dtype).eval(), spec)
        self.window = int(spec.options["max_sequence_length"])
        self.pad_id = 1 if self.tokenizer.pad_token_id is None else int(self.tokenizer.pad_token_id)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        import torch

        ids = list(self.tokenizer(str(self.host.required(request, "prompt")))["input_ids"])
        if len(ids) > self.window:
            raise ValueError(f"{len(ids)} tokens exceed the bundle window of {self.window}")
        padded = ids + [self.pad_id] * (self.window - len(ids))
        mask = [1] * len(ids) + [0] * (self.window - len(ids))
        tokens = torch.tensor([padded], device=self.spec.device)
        attention = torch.tensor([mask], device=self.spec.device)
        logits, model_ms = self.host.timed(
            lambda: self.model(input_ids=tokens, attention_mask=attention).logits[0, : len(ids)].float())
        return self.host.invocation({
            "scored_sequences": 1, "logits": logits.flatten().cpu().tolist(),
            "logits_shape": list(logits.shape),
        }, model_ms)
