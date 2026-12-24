# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qwen4-35B-A3B BF16 official Transformers reference adapter."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping


def _checkpoint_dir(spec: Any) -> Path:
    path = Path(spec.model)
    if path.is_dir():
        return path
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        return Path(
            snapshot_download(repo_id=spec.model, revision=spec.revision, local_files_only=True)
        )
    except LocalEntryNotFoundError:
        return Path(snapshot_download(repo_id=spec.model, revision=spec.revision))


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.spec, self.host, self.torch = spec, host, torch
        root = _checkpoint_dir(spec)
        torch.backends.cuda.matmul.allow_tf32 = False
        self.processor = AutoProcessor.from_pretrained(root, trust_remote_code=True)
        self.model = AutoModelForImageTextToText.from_pretrained(
            root,
            **spec.model_kwargs(),
            device_map=spec.device_map,
            attn_implementation="eager",
        ).eval()

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        prompt = str(self.host.required(request, "prompt"))
        max_new_tokens = int(request.get("max_new_tokens") or 64)
        enable_thinking = bool(request.get("enable_thinking", False))
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        image_path = request.get("image_path")
        if image_path:
            content.insert(0, {"type": "image", "image": self.host.load_image(str(image_path))})
        inputs = self.processor.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
        inputs = inputs.to(self.spec.device)
        prompt_tokens = int(inputs["input_ids"].shape[1])

        def run():
            with self.torch.inference_mode():
                return self.model.generate(
                    **inputs,
                    do_sample=False,
                    max_new_tokens=max_new_tokens,
                    top_k=None,
                    top_p=None,
                )

        sequences, model_ms = self.host.timed(run)
        token_ids = sequences[0, prompt_tokens:].cpu().tolist()
        text = self.processor.tokenizer.decode(token_ids, skip_special_tokens=True)
        return self.host.invocation(
            {
                "text": text,
                "token_ids": token_ids,
                "prompt_tokens": prompt_tokens,
                "output_tokens": len(token_ids),
            },
            model_ms,
            prompt_tokens=prompt_tokens,
        )
