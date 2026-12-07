# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""BridgeTower's Transformers model for ``relevance``, as tests/test_e2e.py runs it:
each query paired with the image through BridgeTowerForImageAndTextRetrieval, scored by
the match logit ``logits[0, 1]``."""

from pathlib import Path
from typing import Any, Mapping


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import (
            AutoTokenizer,
            BridgeTowerForImageAndTextRetrieval,
            BridgeTowerImageProcessor,
            BridgeTowerProcessor,
        )

        self.spec, self.host = spec, host
        pretrained = spec.pretrained_kwargs()
        image_processor = BridgeTowerImageProcessor.from_pretrained(spec.model, **pretrained)
        tokenizer = AutoTokenizer.from_pretrained(spec.model, **pretrained)
        self.processor = BridgeTowerProcessor(image_processor=image_processor, tokenizer=tokenizer)
        self.model = host.maybe_compile(BridgeTowerForImageAndTextRetrieval.from_pretrained(
            spec.model, **spec.model_kwargs(), attn_implementation="eager"
        ).to(spec.device, spec.dtype).eval(), spec)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        image = self.host.load_image(str(self.host.required(request, "image_path")))
        queries = [str(query) for query in self.host.required(request, "queries")]

        def score() -> list[float]:
            values: list[float] = []
            for text in queries:
                encoding = self.processor(image, text, return_tensors="pt")
                batch = {key: value.to(self.spec.device, self.spec.dtype) if value.is_floating_point()
                         else value.to(self.spec.device) for key, value in encoding.items()}
                outputs = self.model(**batch)
                values.append(float(outputs.logits[0, 1].item()))
            return values

        values, model_ms = self.host.timed(score)
        return self.host.invocation({
            "scored_pairs": len(values), "scores": values, "queries": queries,
            "top_class": max(range(len(values)), key=values.__getitem__),
        }, model_ms)
