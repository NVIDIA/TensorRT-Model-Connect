# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""EXAONE 4.5 vision-language reference matching the family's 802,816-pixel budget and non-thinking template."""

from pathlib import Path
from typing import Any, Mapping


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import AutoProcessor, Exaone4_5_ForConditionalGeneration

        self.spec, self.host = spec, host
        self.processor = AutoProcessor.from_pretrained(spec.model, **spec.pretrained_kwargs())
        self.model = host.maybe_compile(
            Exaone4_5_ForConditionalGeneration.from_pretrained(
                spec.model, **spec.model_kwargs(), attn_implementation="sdpa", device_map=spec.device_map
            ).eval(),
            spec,
        )
        self.shortest_edge = int(spec.options.get("shortest_edge", 3136))
        self.longest_edge = int(spec.options.get("longest_edge", 802816))

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        image = self.host.load_image(str(self.host.required(request, "image_path")))
        prompt = str(self.host.required(request, "prompt"))
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            enable_thinking=False,
            images_kwargs={"size": {"shortest_edge": self.shortest_edge, "longest_edge": self.longest_edge}},
        )
        inputs = {
            k: (v.to(self.spec.device, self.spec.dtype) if v.is_floating_point() else v.to(self.spec.device))
            if hasattr(v, "to")
            else v
            for k, v in inputs.items()
        }
        prefix = int(inputs["input_ids"].shape[1])
        limit = int(request.get("max_new_tokens", 128))
        output, model_ms = self.host.timed(
            lambda: self.model.generate(**inputs, max_new_tokens=limit, do_sample=False, use_cache=True)
        )
        ids = output[0, prefix:].tolist()
        text = self.processor.decode(ids, skip_special_tokens=True)
        return self.host.invocation({"text": text, "token_ids": ids, "output_tokens": len(ids)}, model_ms)
