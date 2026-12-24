# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""LLaDA 2.1 Mini official reference adapter wrapping families/llada2_moe/tests/reference.py."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping


_MASK_TOKEN_ID = 156895


def _checkpoint_dir(spec: Any) -> Path:
    from tensorrt_model_connect.model_support import resolve_model

    return resolve_model(spec.model, spec.revision)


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

    def _prefix_ids(self, request: Mapping[str, Any]):
        torch = self.torch
        vocab_size = int(
            getattr(self.model.get_input_embeddings(), "num_embeddings", 0)
            or getattr(self.model.config, "vocab_size", 0)
        )
        max_ctx = int(getattr(self.model.config, "max_position_embeddings", 4096) or 4096)
        if request.get("token_ids") is not None:
            raw_ids = request["token_ids"]
            if (
                not isinstance(raw_ids, list)
                or not raw_ids
                or len(raw_ids) > max_ctx
                or any(
                    isinstance(x, bool)
                    or not isinstance(x, int)
                    or x < 0
                    or (vocab_size > 0 and x >= vocab_size)
                    for x in raw_ids
                )
            ):
                raise self.host.Error(
                    f"token_ids must be 1..{max_ctx} integers in [0, {vocab_size})"
                )
            return torch.tensor([raw_ids], dtype=torch.long, device=self.spec.device)
        prompt = str(self.host.required(request, "prompt"))
        if request.get("use_chat_template"):
            messages: list[dict[str, str]] = []
            if request.get("system_prompt"):
                messages.append({"role": "system", "content": str(request["system_prompt"])})
            messages.append({"role": "user", "content": prompt})
            encoded = self.tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
                return_dict=True,
            )
            return encoded.input_ids.to(self.spec.device)
        return self.tokenizer(prompt, return_tensors="pt").input_ids.to(self.spec.device)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        torch = self.torch
        raw_tokens = request.get("max_new_tokens", 32)
        if (
            isinstance(raw_tokens, bool)
            or not isinstance(raw_tokens, int)
            or not (1 <= raw_tokens <= 2048)
        ):
            raise self.host.Error(
                f"max_new_tokens must be an integer in [1, 2048], got {raw_tokens!r}"
            )
        mode = str(request.get("generation_mode") or "quality").lower()
        if mode == "auto":
            mode = "quality"
        if mode not in ("quality", "speed"):
            raise self.host.Error(
                f"generation_mode must be 'quality', 'speed', or 'auto', got {mode!r}"
            )
        default_threshold = 0.5 if mode == "speed" else 0.7
        raw_threshold = request.get("threshold")
        if raw_threshold is None:
            threshold = default_threshold
        elif isinstance(raw_threshold, bool) or not isinstance(raw_threshold, (int, float)):
            raise self.host.Error(
                f"threshold must be -1 or a finite float in [0, 1], got {raw_threshold!r}"
            )
        else:
            parsed = float(raw_threshold)
            if parsed == -1.0:
                threshold = default_threshold
            elif not math.isfinite(parsed) or not (0.0 <= parsed <= 1.0):
                raise self.host.Error(
                    f"threshold must be -1 or a finite float in [0, 1], got {raw_threshold!r}"
                )
            else:
                threshold = parsed
        editing_threshold = 0.0 if mode == "speed" else 0.5

        ids = self._prefix_ids(request)
        if _MASK_TOKEN_ID in ids[0].tolist():
            raise self.host.Error(
                f"LLaDA continuation prefix must not contain reserved diffusion mask token {_MASK_TOKEN_ID}"
            )
        prompt_tokens = int(ids.shape[1])

        def run():
            with torch.inference_mode():
                return self.model.generate(
                    ids,
                    temperature=0.0,
                    block_length=8,
                    steps=8,
                    gen_length=raw_tokens,
                    threshold=threshold,
                    editing_threshold=editing_threshold,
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
            prompt_tokens=prompt_tokens,
        )
