# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""LayoutLMv3's Transformers reference for ``encode_document``
(``document_words_to_token_features``), matching families/layoutlmv3/tests/reference/."""

from pathlib import Path
from typing import Any, Mapping

import numpy as np


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import LayoutLMv3ImageProcessor, LayoutLMv3Model, LayoutLMv3Tokenizer

        self.spec, self.host = spec, host
        pretrained = spec.pretrained_kwargs()
        self.tokenizer = LayoutLMv3Tokenizer.from_pretrained(spec.model, **pretrained)
        self.processor = LayoutLMv3ImageProcessor.from_pretrained(spec.model, apply_ocr=False, **pretrained)
        self.model = host.maybe_compile(LayoutLMv3Model.from_pretrained(
            spec.model, **spec.model_kwargs()
        ).to(spec.device, spec.dtype).eval(), spec)
        self.length = int(spec.options.get("max_sequence_length") or 128)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        image = self.host.load_image(str(self.host.required(request, "image_path")))
        raw_words = list(self.host.required(request, "words"))
        normalized = bool(request.get("normalized_boxes", False))
        words = [str(item["text"]) for item in raw_words]
        boxes = []
        for item in raw_words:
            box = [float(v) for v in item["box"]]
            if normalized:
                boxes.append([int(1000 * v) for v in box])
            else:
                boxes.append([
                    int(1000 * box[0] / image.width), int(1000 * box[1] / image.height),
                    int(1000 * box[2] / image.width), int(1000 * box[3] / image.height),
                ])
        text_inputs = self.tokenizer(
            words, boxes=boxes, padding="max_length", truncation=True,
            max_length=self.length, return_tensors="pt",
        ).to(self.spec.device)
        pixels = np.asarray(image, dtype=np.float32)
        visual = self.processor(
            images=pixels, input_data_format="channels_last", return_tensors="pt"
        ).pixel_values.to(self.spec.device, self.spec.dtype)
        hidden, model_ms = self.host.timed(
            lambda: self.model(**text_inputs, pixel_values=visual).last_hidden_state[0, : self.length].float())
        return self.host.invocation({
            "encoded_documents": 1,
            "values": hidden.flatten().cpu().tolist(),
            "shape": list(hidden.shape),
        }, model_ms)
