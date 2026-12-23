# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""LLaDA 2.1 Mini official reference adapter wrapping families/llada2_moe/tests/reference.py."""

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
        from transformers import AutoTokenizer
        from families.llada2_moe.tests.reference import upstream

        if not getattr(spec, "trust_remote_code", False):
            raise host.Error("LLaDA2 reference adapter requires trust_remote_code=True")
        self.spec, self.host, self.torch = spec, host, torch
        root = _checkpoint_dir(spec)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        source = upstream(root)
        config = source.LLaDA2MoeConfig.from_dict(
            json.loads((root / "config.json").read_text(encoding="utf-8"))
        )
        config._attn_implementation = "eager"
        self.model = (
            source.LLaDA2MoeModelLM.from_pretrained(
                root,
                config=config,
                dtype=spec.dtype,
                local_files_only=True,
            )
            .to(spec.device)
            .eval()
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            root, trust_remote_code=False, local_files_only=True
        )

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        torch = self.torch
        prompt = str(self.host.required(request, "prompt"))
        raw_tokens = request.get("max_new_tokens", 32)
        if (
            isinstance(raw_tokens, bool)
            or not isinstance(raw_tokens, int)
            or not (1 <= raw_tokens <= 2048)
        ):
            raise self.host.Error(
                f"max_new_tokens must be an integer in [1, 2048], got {raw_tokens!r}"
            )
        max_new_tokens = raw_tokens
        ids = self.tokenizer(prompt, return_tensors="pt").input_ids.to(self.spec.device)
        prompt_tokens = int(ids.shape[1])

        def run():
            with torch.inference_mode():
                return self.model.generate(
                    ids,
                    temperature=0.0,
                    block_length=8,
                    steps=8,
                    gen_length=max_new_tokens,
                    threshold=0.95,
                    editing_threshold=0.0,
                    max_post_steps=16,
                    eos_early_stop=True,
                )[0]

        output_ids, model_ms = self.host.timed(run)
        token_ids = output_ids.detach().cpu().tolist()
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
