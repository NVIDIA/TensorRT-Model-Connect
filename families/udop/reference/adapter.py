# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""UDOP document QA greedy reference for ``generate`` (``images_text_to_text``)."""

import json
from pathlib import Path
from typing import Any, Mapping


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import AutoProcessor, UdopForConditionalGeneration

        self.spec, self.host = spec, host
        self.processor = AutoProcessor.from_pretrained(
            spec.model, apply_ocr=False, use_fast=False, **spec.pretrained_kwargs()
        )
        self.model = host.maybe_compile(
            UdopForConditionalGeneration.from_pretrained(
                spec.model, **spec.model_kwargs(), device_map=spec.device_map
            ).eval(),
            spec,
        )

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        image = self.host.load_image(str(self.host.required(request, "image_path")))
        prompt = str(self.host.required(request, "prompt"))
        raw_ocr = self.host.required(request, "ocr_words_json")
        entries = json.loads(raw_ocr) if isinstance(raw_ocr, str) else raw_ocr
        if not isinstance(entries, list) or not entries:
            raise self.host.Error("UDOP requires a non-empty ocr_words_json list")
        words, boxes = zip(*entries, strict=True)
        encoding = self.processor(
            image,
            prompt,
            text_pair=list(words),
            boxes=list(boxes),
            return_tensors="pt",
        )
        batch = {
            k: (v.to(self.spec.device, self.spec.dtype) if v.is_floating_point() else v.to(self.spec.device))
            if hasattr(v, "to")
            else v
            for k, v in encoding.items()
        }
        limit = int(request.get("max_new_tokens", 16))
        output, model_ms = self.host.timed(
            lambda: self.model.generate(**batch, max_new_tokens=limit, do_sample=False, num_beams=1)
        )
        seq = output[0].tolist()
        ids = seq[1:] if seq and seq[0] == 0 else seq
        text = self.processor.decode(ids, skip_special_tokens=True)
        return self.host.invocation({"text": text, "token_ids": ids, "output_tokens": len(ids)}, model_ms)
