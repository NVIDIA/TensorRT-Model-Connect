# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""DiffusionGemma official Transformers reference adapter for ``generate`` (``text_continuation``)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Mapping

_THOUGHT_CHANNEL_RE = re.compile(r"<\|channel>thought.*?<channel\|>", re.DOTALL)


def _checkpoint_dir(spec: Any) -> Path:
    path = Path(spec.model)
    if path.is_dir():
        return path
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id=spec.model, revision=spec.revision))


def _visible_text(tokenizer: Any, token_ids: list[int]) -> str:
    raw = tokenizer.decode(token_ids, skip_special_tokens=False)
    stripped = _THOUGHT_CHANNEL_RE.sub("", raw)
    # Remove any remaining special tokens while keeping the answer outside thought channels.
    for token in getattr(tokenizer, "all_special_tokens", ()) or ():
        if token:
            stripped = stripped.replace(token, "")
    return stripped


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
        raw_tokens = request.get("max_new_tokens", 32)
        if (
            isinstance(raw_tokens, bool)
            or not isinstance(raw_tokens, int)
            or not (1 <= raw_tokens <= 4096)
        ):
            raise self.host.Error(
                f"max_new_tokens must be an integer in [1, 4096], got {raw_tokens!r}"
            )
        raw_seed = request.get("seed", 0)
        if isinstance(raw_seed, bool) or not isinstance(raw_seed, int) or raw_seed < 0:
            raise self.host.Error(f"seed must be a non-negative integer, got {raw_seed!r}")

        if request.get("token_ids") is not None:
            raw_ids = request["token_ids"]
            if (
                not isinstance(raw_ids, list)
                or not raw_ids
                or any(isinstance(x, bool) or not isinstance(x, int) for x in raw_ids)
            ):
                raise self.host.Error("token_ids must be a non-empty list of integers")
            input_ids = torch.tensor([raw_ids], dtype=torch.long, device=self.spec.device)
            inputs = {
                "input_ids": input_ids,
                "attention_mask": torch.ones_like(input_ids),
            }
        else:
            prompt = str(self.host.required(request, "prompt"))
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.spec.device)
        prompt_tokens = int(inputs["input_ids"].shape[1])

        def run():
            torch.manual_seed(raw_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(raw_seed)
            with torch.inference_mode():
                return self.model.generate(
                    **inputs,
                    max_new_tokens=raw_tokens,
                    do_sample=False,
                )

        output, model_ms = self.host.timed(run)
        sequences = output.sequences if hasattr(output, "sequences") else output
        if isinstance(sequences, tuple):
            sequences = sequences[0]
        token_ids = sequences[0, prompt_tokens:].detach().cpu().tolist()
        text = _visible_text(self.tokenizer, token_ids)
        return self.host.invocation(
            {
                "text": text,
                "token_ids": token_ids,
                "prompt_tokens": prompt_tokens,
                "output_tokens": len(token_ids),
            },
            model_ms,
        )
