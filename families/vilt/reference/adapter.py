# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ViLT's Transformers VQA classifier for ``generate`` (``images_text_to_text``), as
tests/test_e2e.py runs it: uses ViltProcessor(use_fast=False) and ViltForQuestionAnswering,
returning the argmax label string from ``config.id2label``."""

from pathlib import Path
from typing import Any, Mapping


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import ViltForQuestionAnswering, ViltProcessor

        self.spec, self.host = spec, host
        self.processor = ViltProcessor.from_pretrained(
            spec.model, **spec.pretrained_kwargs(), use_fast=False)
        self.model = host.maybe_compile(ViltForQuestionAnswering.from_pretrained(
            spec.model, **spec.model_kwargs()
        ).to(spec.device, spec.dtype).eval(), spec)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        image = self.host.load_image(str(self.host.required(request, "image_path")))
        question = str(self.host.required(request, "prompt"))
        encoding = self.processor(images=image, text=question, return_tensors="pt")
        batch = {key: value.to(self.spec.device, self.spec.dtype) if value.is_floating_point()
                 else value.to(self.spec.device) for key, value in encoding.items()}
        logits, model_ms = self.host.timed(lambda: self.model(**batch).logits[0])
        answer = str(self.model.config.id2label[int(logits.argmax())])
        return self.host.invocation({"text": answer, "token_ids": [], "output_tokens": 0}, model_ms)
