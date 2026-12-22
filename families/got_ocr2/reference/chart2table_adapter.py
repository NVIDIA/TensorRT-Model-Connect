# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""PP-Chart2Table official Transformers GOT-OCR 2.0 reference adapter,
matching families/got_ocr2/tests/reference.py (chart=True)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping


def _checkpoint_dir(spec: Any) -> Path:
    path = Path(spec.model)
    if path.is_dir():
        return path
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id=spec.model, revision=spec.revision))


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        import torch
        from transformers import (
            AutoTokenizer,
            GotOcr2Config,
            GotOcr2ForConditionalGeneration,
            GotOcr2ImageProcessor,
        )

        self.spec, self.host, self.torch = spec, host, torch
        root = _checkpoint_dir(spec)
        metadata = json.loads((root / "config.json").read_text(encoding="utf-8"))
        metadata.pop("model_type", None)
        config = GotOcr2Config(**metadata)

        self.tokenizer = AutoTokenizer.from_pretrained(
            root, local_files_only=True, trust_remote_code=False
        )
        prompt = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": [{"type": "image"}]}],
            chat_template=(root / "chat_template.jinja").read_text(encoding="utf-8"),
            add_generation_prompt=True,
            tokenize=False,
        )
        self.prompt_tokens = self.tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
        self.image_processor = GotOcr2ImageProcessor.from_pretrained(root, local_files_only=True)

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
                config=config,
            )
            self.model = model.to(spec.device).eval()
        finally:
            torch.backends.cudnn.allow_tf32 = prev_cudnn
            torch.set_float32_matmul_precision(prev_matmul)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        torch = self.torch
        image = self.host.load_image(str(self.host.required(request, "image_path"))).convert("RGB")
        max_new_tokens = int(request.get("max_new_tokens") or 128)
        pixel_values = self.image_processor(images=image, return_tensors="pt").pixel_values
        batch = {key: value.to(self.spec.device) for key, value in self.prompt_tokens.items()}
        batch["pixel_values"] = pixel_values.to(self.spec.device, dtype=self.spec.dtype)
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
                    )
            finally:
                torch.backends.cudnn.allow_tf32 = prev_cudnn
                torch.set_float32_matmul_precision(prev_matmul)

        sequences, model_ms = self.host.timed(run)
        token_ids = sequences[0, prompt_len:].cpu().tolist()
        text = self.tokenizer.decode(
            token_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        return self.host.invocation(
            {
                "text": text,
                "token_ids": token_ids,
                "prompt_tokens": prompt_len,
                "output_tokens": len(token_ids),
            },
            model_ms,
        )
