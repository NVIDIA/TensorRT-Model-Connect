# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""NanoChat official standalone PyTorch reference adapter using families/nanochat/tests/reference.py
and tiktoken tokenizer parsing (matching families/nanochat/tests/test_e2e.py)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

DEFAULT_MAX_NEW_TOKENS = 32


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
        temperature = request.get("temperature", 0.0)
        top_k = request.get("top_k", 1)
        if temperature not in (None, 0, 0.0) and top_k != 1:
            raise self.host.Error(
                f"NanoChat reference supports greedy decoding only (got temperature={temperature!r}, top_k={top_k!r})"
            )
        encoded = [self.config.bos, *self.tokenizer.encode_ordinary(prompt)]
        capacity = int(getattr(self.config, "sequence_len", 1024))
        remaining = capacity - len(encoded)
        raw_tokens = request.get("max_new_tokens", DEFAULT_MAX_NEW_TOKENS)
        if (
            isinstance(raw_tokens, bool)
            or not isinstance(raw_tokens, int)
            or raw_tokens < 1
            or raw_tokens > remaining
        ):
            raise self.host.Error(
                f"max_new_tokens must be an integer in [1, {remaining}] for prompt length {len(encoded)}, got {raw_tokens!r}"
            )

        def run() -> list[int]:
            with self.torch.inference_mode():
                return list(generate(encoded, self.weights, self.config, raw_tokens))

        tokens, model_ms = self.host.timed(run)
        decoded = self.tokenizer.decode([tok for tok in tokens if tok != self.config.bos])
        return self.host.invocation(
            {"text": decoded, "token_ids": tokens, "output_tokens": len(tokens)},
            model_ms,
        )
