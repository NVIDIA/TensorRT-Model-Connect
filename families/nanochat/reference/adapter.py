# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""NanoChat official standalone PyTorch reference adapter using families/nanochat/tests/reference.py
and tiktoken tokenizer parsing (matching families/nanochat/tests/test_e2e.py)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        import tiktoken
        import torch
        from families.nanochat.checkpoint import Config, load_weights, parse_tokenizer
        from tensorrt_model_connect.model_support import resolve_model

        self.spec, self.host, self.torch = spec, host, torch
        root = resolve_model(spec.model, spec.revision)
        torch.backends.cuda.matmul.allow_tf32 = False
        self.config = Config.from_json((root / "config.json").read_bytes())
        state = load_weights(root / "pytorch_model.bin", self.config)
        self.weights = {name: tensor.to(spec.device) for name, tensor in state.items()}
        pattern, ranks, special = parse_tokenizer((root / "tokenizer.pkl").read_bytes())
        self.tokenizer = tiktoken.Encoding(
            "nanochat-reference", pat_str=pattern, mergeable_ranks=ranks, special_tokens=special
        )

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        from families.nanochat.tests.reference import generate

        prompt = str(self.host.required(request, "prompt"))
        raw_tokens = request.get("max_new_tokens", 16)
        if (
            isinstance(raw_tokens, bool)
            or not isinstance(raw_tokens, int)
            or not (1 <= raw_tokens <= 256)
        ):
            raise self.host.Error(
                f"max_new_tokens must be an integer in [1, 256], got {raw_tokens!r}"
            )
        encoded = [self.config.bos, *self.tokenizer.encode_ordinary(prompt)]

        def run() -> list[int]:
            with self.torch.inference_mode():
                return list(generate(encoded, self.weights, self.config, raw_tokens))

        tokens, model_ms = self.host.timed(run)
        decoded = self.tokenizer.decode([tok for tok in tokens if tok != self.config.bos])
        return self.host.invocation(
            {"text": decoded, "token_ids": tokens, "output_tokens": len(tokens)},
            model_ms,
        )
