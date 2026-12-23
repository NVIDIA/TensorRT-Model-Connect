# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPM-Ant official Transformers base-model reference adapter using CpmAntModel + released lm_head.weight
(matching families/cpmant/tests/test_e2e.py; Transformers 5.x's causal wrapper misties lm_head)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        import torch
        from tensorrt_model_connect.model_support import resolve_model
        from transformers import CpmAntModel, CpmAntTokenizer

        self.spec, self.host, self.torch = spec, host, torch
        root = resolve_model(spec.model, spec.revision)
        self.tokenizer = CpmAntTokenizer(str(root / "vocab.txt"))
        self.model = (
            CpmAntModel.from_pretrained(
                root,
                dtype=spec.dtype,
                use_safetensors=False,
                local_files_only=True,
            )
            .to(spec.device)
            .eval()
        )
        index = json.loads((root / "pytorch_model.bin.index.json").read_text(encoding="utf-8"))
        shard = index["weight_map"]["input_embedding.weight"]
        state = torch.load(root / shard, map_location="cpu", weights_only=True, mmap=True)
        self.head = state["lm_head.weight"].to(device=spec.device, dtype=spec.dtype)
        self.vocab_size = int(self.model.config.vocab_size)
        self.eos_id = int(self.model.config.eos_token_id)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        torch = self.torch
        if request.get("token_ids") is not None:
            raw_ids = request["token_ids"]
            if (
                not isinstance(raw_ids, list)
                or not raw_ids
                or any(
                    isinstance(t, bool) or not isinstance(t, int) or t < 0 or t >= self.vocab_size
                    for t in raw_ids
                )
            ):
                raise self.host.Error(
                    "token_ids must be a non-empty list of valid CPM-Ant token IDs"
                )
            prefix = [int(t) for t in raw_ids]
        else:
            prompt = str(self.host.required(request, "prompt"))
            prefix = [int(t) for t in self.tokenizer.encode(prompt)]
        raw_tokens = request.get("max_new_tokens", 16)
        if (
            isinstance(raw_tokens, bool)
            or not isinstance(raw_tokens, int)
            or not (1 <= raw_tokens <= 128)
        ):
            raise self.host.Error(
                f"max_new_tokens must be an integer in [1, 128], got {raw_tokens!r}"
            )

        def run() -> list[int]:
            tokens = list(prefix)
            cache = None
            generated: list[int] = []
            prev_tf32 = torch.backends.cuda.matmul.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = False
            try:
                with torch.inference_mode():
                    for _ in range(raw_tokens):
                        result = self.model(
                            torch.tensor([tokens], device=self.spec.device),
                            past_key_values=cache,
                            use_cache=True,
                        )
                        cache = result.past_key_values
                        logits = torch.nn.functional.linear(
                            result.last_hidden_state[0, -1], self.head[1:]
                        )
                        next_id = int(logits.argmax().item()) + 1
                        generated.append(next_id)
                        if next_id == self.eos_id:
                            break
                        tokens.append(next_id)
            finally:
                torch.backends.cuda.matmul.allow_tf32 = prev_tf32
            return generated

        ids, model_ms = self.host.timed(run)
        text = self.tokenizer.decode(ids, skip_special_tokens=True)
        return self.host.invocation(
            {"text": text, "token_ids": ids, "output_tokens": len(ids)},
            model_ms,
        )
