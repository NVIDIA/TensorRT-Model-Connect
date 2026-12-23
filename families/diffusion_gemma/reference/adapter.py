# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""DiffusionGemma official Transformers reference adapter for ``generate`` (``text_continuation``)."""

from __future__ import annotations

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
        from transformers import AutoTokenizer, DiffusionGemmaForBlockDiffusion

        self.spec, self.host, self.torch = spec, host, torch
        root = _checkpoint_dir(spec)
        if spec.precision == "fp32":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        self.tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True)
        self.model = DiffusionGemmaForBlockDiffusion.from_pretrained(
            root,
            dtype=spec.dtype,
            device_map=spec.device_map,
            attn_implementation="eager",
            local_files_only=True,
        ).eval()

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        torch = self.torch
        prompt = str(self.host.required(request, "prompt"))
        raw_tokens = request.get("max_new_tokens", 32)
        if (
            isinstance(raw_tokens, bool)
            or not isinstance(raw_tokens, int)
            or not (1 <= raw_tokens <= 4096)
        ):
            raise self.host.Error(
                f"max_new_tokens must be an integer in [1, 4096], got {raw_tokens!r}"
            )
        max_new_tokens = raw_tokens
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.spec.device)
        prompt_tokens = int(inputs["input_ids"].shape[1])

        def run():
            with torch.inference_mode():
                return self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                )

        output, model_ms = self.host.timed(run)
        sequences = output.sequences if hasattr(output, "sequences") else output
        if isinstance(sequences, tuple):
            sequences = sequences[0]
        token_ids = sequences[0, prompt_tokens:].detach().cpu().tolist()
        text = self.tokenizer.decode(token_ids, skip_special_tokens=True)
        return self.host.invocation(
            {
                "text": text,
                "token_ids": token_ids,
                "prompt_tokens": prompt_tokens,
                "output_tokens": len(token_ids),
            },
            model_ms,
        )
