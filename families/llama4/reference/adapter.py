# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Llama 4 multimodal official Transformers reference adapter,
materializing Llama4VisionRotaryEmbedding when Transformers leaves freqs_ci on meta
(matching families/llama4/tests/test_e2e.py)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        import torch
        from tensorrt_model_connect.model_support import resolve_model
        from transformers import AutoProcessor, Llama4ForConditionalGeneration
        from transformers.models.llama4.modeling_llama4 import Llama4VisionRotaryEmbedding

        self.spec, self.host, self.torch = spec, host, torch
        root = resolve_model(spec.model, spec.revision)
        self.processor = AutoProcessor.from_pretrained(
            root, local_files_only=True, trust_remote_code=False
        )
        model = (
            Llama4ForConditionalGeneration.from_pretrained(
                root,
                local_files_only=True,
                dtype=spec.dtype,
                attn_implementation="eager",
                trust_remote_code=False,
            )
            .eval()
            .to(spec.device)
        )
        if model.vision_model.rotary_embedding.freqs_ci.is_meta:
            model.vision_model.rotary_embedding = Llama4VisionRotaryEmbedding(
                model.config.vision_config
            ).to(spec.device)
        self.model = model

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        torch = self.torch
        prompt = str(self.host.required(request, "prompt"))
        raw_tokens = request.get("max_new_tokens", 128)
        if (
            isinstance(raw_tokens, bool)
            or not isinstance(raw_tokens, int)
            or not (1 <= raw_tokens <= 2048)
        ):
            raise self.host.Error(
                f"max_new_tokens must be an integer in [1, 2048], got {raw_tokens!r}"
            )
        image_paths = request.get("image_paths") or (
            [request["image_path"]] if request.get("image_path") else []
        )
        content: list[dict[str, Any]] = [
            {"type": "image", "image": self.host.load_image(str(path)).convert("RGB")}
            for path in image_paths
        ]
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]
        inputs = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
        gpu_inputs = {
            k: v.to(self.spec.device, dtype=self.spec.dtype)
            if v.is_floating_point()
            else v.to(self.spec.device)
            for k, v in inputs.items()
        }
        prompt_len = int(gpu_inputs["input_ids"].shape[1])

        def run():
            with torch.inference_mode():
                return self.model.generate(
                    **gpu_inputs,
                    max_new_tokens=raw_tokens,
                    do_sample=False,
                )

        sequences, model_ms = self.host.timed(run)
        token_ids = sequences[0, prompt_len:].detach().cpu().tolist()
        text = self.processor.tokenizer.decode(token_ids, skip_special_tokens=True)
        return self.host.invocation(
            {"text": text, "token_ids": token_ids, "output_tokens": len(token_ids)},
            model_ms,
        )
