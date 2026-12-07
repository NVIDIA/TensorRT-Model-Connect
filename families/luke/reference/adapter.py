# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""LUKE's Transformers entity-pair relation classifier for ``relation_scores``
(``text_entity_pair_to_relation_scores``), matching families/luke/tests/test_e2e.py."""

from pathlib import Path
from typing import Any, Mapping


def _byte_span_to_char_span(text: str, span: Any) -> tuple[int, int]:
    raw = text.encode("utf-8")
    begin, end = int(span[0]), int(span[1])
    return len(raw[:begin].decode("utf-8")), len(raw[:end].decode("utf-8"))


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import LukeForEntityPairClassification, LukeTokenizer

        self.spec, self.host = spec, host
        self.tokenizer = LukeTokenizer.from_pretrained(
            spec.model, task="entity_pair_classification", **spec.pretrained_kwargs()
        )
        self.model = host.maybe_compile(LukeForEntityPairClassification.from_pretrained(
            spec.model, **spec.model_kwargs()
        ).to(spec.device, spec.dtype).eval(), spec)
        self.max_length = int(spec.options.get("max_sequence_length") or 128)
        self.labels = [
            str(self.model.config.id2label[index]) for index in range(self.model.config.num_labels)
        ]

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        text = str(request.get("prompt") if "prompt" in request else self.host.required(request, "text"))
        spans = [
            _byte_span_to_char_span(text, self.host.required(request, "subject_span")),
            _byte_span_to_char_span(text, self.host.required(request, "object_span")),
        ]
        inputs = self.tokenizer(
            text,
            entity_spans=spans,
            padding="max_length",
            max_length=self.max_length,
            max_entity_length=2,
            return_token_type_ids=True,
            return_tensors="pt",
        ).to(self.spec.device)
        logits, model_ms = self.host.timed(lambda: self.model(**inputs).logits[0].float())
        scores = logits.cpu().tolist()
        top_class = max(range(len(scores)), key=scores.__getitem__) if scores else -1
        return self.host.invocation({
            "scored_relations": 1,
            "scores": scores,
            "score_kind": "logit",
            "labels": self.labels,
            "top_class": top_class,
            "top_score": scores[top_class] if top_class >= 0 else None,
        }, model_ms)
