# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPM-Ant official Transformers base-model reference adapter using CpmAntModel + released lm_head.weight
(matching families/cpmant/tests/test_e2e.py; Transformers 5.x's causal wrapper misties lm_head)."""

from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path
from typing import Any, Mapping

_SHARD_RE = re.compile(r"pytorch_model-\d{5}-of-\d{5}\.bin")
_MAX_POSITION_CAPACITY = 2048


def _allowed_shard_roots(snapshot_root: Path) -> tuple[Path, ...]:
    resolved = snapshot_root.resolve()
    roots = [resolved]
    if resolved.parent.name == "snapshots":
        blobs = (resolved.parent.parent / "blobs").resolve()
        if blobs.is_dir():
            roots.append(blobs)
    return tuple(roots)


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        import torch
        from tensorrt_model_connect.model_support import resolve_model
        from transformers import CpmAntModel, CpmAntTokenizer

        self.spec, self.host, self.torch = spec, host, torch
        root = resolve_model(spec.model, spec.revision).resolve()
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
        if not isinstance(shard, str) or not _SHARD_RE.fullmatch(shard):
            raise ValueError(f"unexpected CPM-Ant shard name: {shard!r}")
        shard_entry = root / shard
        shard_path = shard_entry.resolve()
        allowed_roots = _allowed_shard_roots(root)
        if (
            not any(shard_path.is_relative_to(allowed) for allowed in allowed_roots)
            or not shard_path.is_file()
        ):
            raise ValueError(f"CPM-Ant shard escapes checkpoint cache: {shard!r}")
        state = torch.load(
            shard_path,
            map_location="cpu",
            weights_only=True,
            mmap=zipfile.is_zipfile(shard_path),
        )
        if not isinstance(state, dict) or not isinstance(state.get("lm_head.weight"), torch.Tensor):
            raise ValueError("CPM-Ant shard missing tensor lm_head.weight")
        head = state["lm_head.weight"]
        self.vocab_size = int(self.model.config.vocab_size)
        expected_shape = (self.vocab_size, int(self.model.config.hidden_size))
        if tuple(head.shape) != expected_shape:
            raise ValueError(
                f"unexpected lm_head.weight shape {tuple(head.shape)} != {expected_shape}"
            )
        self.head = head.to(device=spec.device, dtype=spec.dtype)
        self.eos_id = int(self.model.config.eos_token_id)
        prompt_length = int(getattr(self.model.config, "prompt_length", 32))
        model_cap = max(1, _MAX_POSITION_CAPACITY - prompt_length)
        opt_cap = spec.options.get("max_sequence_length")
        self.max_available = (
            min(int(opt_cap), model_cap) if isinstance(opt_cap, int) and opt_cap > 0 else model_cap
        )

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        torch = self.torch
        if request.get("token_ids") is not None:
            raw_ids = request["token_ids"]
            if (
                not isinstance(raw_ids, list)
                or not raw_ids
                or len(raw_ids) > self.max_available
                or any(
                    isinstance(t, bool) or not isinstance(t, int) or t < 0 or t >= self.vocab_size
                    for t in raw_ids
                )
            ):
                raise self.host.Error(
                    f"token_ids must be a non-empty list of at most {self.max_available} valid CPM-Ant token IDs"
                )
            prefix = [int(t) for t in raw_ids]
        else:
            prompt = str(self.host.required(request, "prompt"))
            prefix = [int(t) for t in self.tokenizer.encode(prompt)]
            if not prefix or len(prefix) > self.max_available:
                raise self.host.Error(
                    f"encoded prompt length {len(prefix)} outside [1, {self.max_available}]"
                )
        raw_tokens = request.get("max_new_tokens", 16)
        if (
            isinstance(raw_tokens, bool)
            or not isinstance(raw_tokens, int)
            or not (1 <= raw_tokens <= 128)
            or len(prefix) + raw_tokens - 1 > self.max_available
        ):
            raise self.host.Error(
                f"max_new_tokens {raw_tokens!r} exceeds CPM-Ant sequence capacity ({self.max_available})"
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
        # Preserve <unk> tokens identically to the native runtime and families/cpmant/tests/test_e2e.py.
        text = self.tokenizer.decode(ids)
        return self.host.invocation(
            {"text": text, "token_ids": ids, "output_tokens": len(ids)},
            model_ms,
        )
