# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""EuroBERT's Transformers token-classification model for ``head_scores``
(``text_to_head_scores``), returning flattened per-token class logits matching the
TRTMC worker's ``values`` and ``shape`` fields."""

from pathlib import Path
from typing import Any, Mapping


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import AutoTokenizer, EuroBertForTokenClassification

        self.spec, self.host = spec, host
        self.tokenizer = AutoTokenizer.from_pretrained(spec.model, **spec.pretrained_kwargs())
        self.model = host.maybe_compile(EuroBertForTokenClassification.from_pretrained(
            spec.model, **spec.model_kwargs(), attn_implementation="eager"
        ).to(spec.device, spec.dtype).eval(), spec)
        self.max_length = int(spec.options.get("max_sequence_length") or 512)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        prompt = str(self.host.required(request, "prompt"))
        batch = self.tokenizer(
            prompt, return_tensors="pt", truncation=True, max_length=self.max_length
        ).to(self.spec.device)
        logits, model_ms = self.host.timed(lambda: self.model(input_ids=batch["input_ids"]).logits[0].float())
        values = logits.flatten().cpu().tolist()
        return self.host.invocation({
            "head_score_tensors": 1, "head_score_values": len(values), "values": values,
            "shape": list(logits.shape), "score_kind": "logit", "pooling": "none", "normalization": "none",
        }, model_ms)
