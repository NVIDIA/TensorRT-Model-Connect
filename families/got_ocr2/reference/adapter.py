# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GOT-OCR 2.0 official Transformers reference adapter,
matching families/got_ocr2/tests/reference.py (chart=False)."""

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
        from transformers import AutoProcessor, GotOcr2ForConditionalGeneration

        self.spec, self.host, self.torch = spec, host, torch
        root = _checkpoint_dir(spec)
        self.processor = AutoProcessor.from_pretrained(root, local_files_only=True, use_fast=False)
        prev_matmul = torch.get_float32_matmul_precision()
        prev_cudnn = torch.backends.cudnn.allow_tf32
        try:
            torch.set_float32_matmul_precision("highest")
            torch.backends.cudnn.allow_tf32 = False
            model = GotOcr2ForConditionalGeneration.from_pretrained(
                root,
                local_files_only=True,
                dtype=spec.dtype,
                attn_implementation="eager",
            )
            self.model = model.to(spec.device).eval()
        finally:
            torch.backends.cudnn.allow_tf32 = prev_cudnn
            torch.set_float32_matmul_precision(prev_matmul)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        torch = self.torch
        image = self.host.load_image(str(self.host.required(request, "image_path"))).convert("RGB")
        max_new_tokens = int(request.get("max_new_tokens") or 128)
        batch = self.processor(images=image, return_tensors="pt").to(self.spec.device)
        if "pixel_values" in batch:
            batch["pixel_values"] = batch["pixel_values"].to(dtype=self.spec.dtype)
        prompt_len = int(batch["input_ids"].shape[1])

        def run():
            prev_matmul = torch.get_float32_matmul_precision()
            prev_cudnn = torch.backends.cudnn.allow_tf32
            try:
                torch.set_float32_matmul_precision("highest")
                torch.backends.cudnn.allow_tf32 = False
                with torch.inference_mode():
                    return self.model.generate(
                        **batch,
                        do_sample=False,
                        max_new_tokens=max_new_tokens,
                        tokenizer=self.processor.tokenizer,
                        stop_strings="<|im_end|>",
                    )
            finally:
                torch.backends.cudnn.allow_tf32 = prev_cudnn
                torch.set_float32_matmul_precision(prev_matmul)

        sequences, model_ms = self.host.timed(run)
        token_ids = sequences[0, prompt_len:].cpu().tolist()
        text = self.processor.decode(token_ids, skip_special_tokens=True)
        return self.host.invocation(
            {
                "text": text,
                "token_ids": token_ids,
                "prompt_tokens": prompt_len,
                "output_tokens": len(token_ids),
            },
            model_ms,
            prompt_tokens=prompt_len,
        )
