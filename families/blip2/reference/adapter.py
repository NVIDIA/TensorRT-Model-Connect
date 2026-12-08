# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""BLIP-2 question answering through the checkpoint's image and text processor."""

from pathlib import Path
from typing import Any, Mapping


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.spec, self.host = spec, host
        self.processor = AutoProcessor.from_pretrained(spec.model, use_fast=False, **spec.pretrained_kwargs())
        self.model = host.maybe_compile(AutoModelForImageTextToText.from_pretrained(
            spec.model, attn_implementation="eager", device_map=spec.device_map, **spec.model_kwargs()).eval(), spec)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        image = self.host.load_image(str(self.host.required(request, "image_path")))
        prompt = str(self.host.required(request, "prompt"))
        inputs = self.processor(images=image, text=prompt, return_tensors="pt").to(self.spec.device)
        inputs["pixel_values"] = inputs["pixel_values"].to(self.spec.dtype)
        prefix = inputs["input_ids"].shape[1]
        limit = int(request.get("max_new_tokens", 32))
        output, model_ms = self.host.timed(
            lambda: self.model.generate(**inputs, max_new_tokens=limit, do_sample=False, num_beams=1))
        ids = output[0, prefix:].tolist()
        text = self.processor.decode(ids, skip_special_tokens=True)
        return self.host.invocation({"text": text, "token_ids": ids, "output_tokens": len(ids)}, model_ms)
