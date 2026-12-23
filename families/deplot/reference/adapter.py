# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""DePlot official Transformers Pix2Struct reference adapter,
matching families/deplot/tests/test_e2e.py."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

DEFAULT_PROMPT = "Generate underlying data table of the figure below:"


def _checkpoint_dir(spec: Any) -> Path:
    from tensorrt_model_connect.model_support import resolve_model

    return resolve_model(spec.model, spec.revision)


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        import torch
        from transformers import AutoProcessor, Pix2StructForConditionalGeneration

        self.spec, self.host, self.torch = spec, host, torch
        root = _checkpoint_dir(spec)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.processor = AutoProcessor.from_pretrained(
            root, trust_remote_code=False, use_fast=False
        )
        self.model = (
            Pix2StructForConditionalGeneration.from_pretrained(
                root, dtype=spec.dtype, trust_remote_code=False
            )
            .to(spec.device)
            .eval()
        )

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        torch = self.torch
        image = self.host.load_image(str(self.host.required(request, "image_path"))).convert("RGB")
        prompt = str(request.get("prompt") or DEFAULT_PROMPT)
        raw_tokens = request.get("max_new_tokens", 128)
        if (
            isinstance(raw_tokens, bool)
            or not isinstance(raw_tokens, int)
            or not (1 <= raw_tokens <= 512)
        ):
            raise self.host.Error(
                f"max_new_tokens must be an integer in [1, 512], got {raw_tokens!r}"
            )
        inputs = self.processor(images=image, text=prompt, return_tensors="pt").to(self.spec.device)

        def run():
            with torch.inference_mode():
                return self.model.generate(
                    **inputs,
                    max_new_tokens=raw_tokens,
                    do_sample=False,
                    num_beams=1,
                )

        sequences, model_ms = self.host.timed(run)
        token_ids = sequences[0].detach().cpu().tolist()[1:]
        text = self.processor.tokenizer.decode(
            token_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        return self.host.invocation(
            {
                "text": text,
                "token_ids": token_ids,
                "output_tokens": len(token_ids),
            },
            model_ms,
        )
