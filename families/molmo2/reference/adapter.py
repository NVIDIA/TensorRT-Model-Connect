# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned Molmo2 image prompt expansion and continuation decoding."""

from pathlib import Path
from typing import Any, Mapping


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from huggingface_hub import snapshot_download
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.spec, self.host = spec, host
        # The pinned Transformers release selects the tokenizer when resolving
        # this processor by Hub ID. Use the pinned directory as family E2E does.
        directory = Path(spec.model)
        if not directory.is_dir():
            directory = Path(snapshot_download(spec.model, revision=spec.revision))
        self.processor = AutoProcessor.from_pretrained(
            directory, local_files_only=True, trust_remote_code=spec.trust_remote_code)
        self.model = host.maybe_compile(AutoModelForImageTextToText.from_pretrained(
            directory, local_files_only=True, device_map=spec.device_map, **spec.model_kwargs()).eval(), spec)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        image = self.host.load_image(str(self.host.required(request, "image_path")))
        question = str(self.host.required(request, "prompt"))
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
        prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[prompt], images=[image], return_tensors="pt").to(self.spec.device)
        limit = int(request.get("max_new_tokens", 16))
        sequence, model_ms = self.host.timed(
            lambda: self.model.generate(**inputs, max_new_tokens=limit, do_sample=False))
        ids = sequence[0, inputs["input_ids"].shape[1]:].tolist()
        text = self.processor.tokenizer.decode(ids, skip_special_tokens=True)
        return self.host.invocation({"text": text, "token_ids": ids, "output_tokens": len(ids)}, model_ms)
