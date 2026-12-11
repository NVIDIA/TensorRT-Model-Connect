# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native Transformers XLMWithLMHeadModel reference for ``token_scores`` (``masked_text_to_token_scores``)."""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Any, Mapping

_TF32_LOCK = threading.Lock()


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import XLMWithLMHeadModel

        self.spec, self.host = spec, host
        self.model = host.maybe_compile(
            XLMWithLMHeadModel.from_pretrained(spec.model, **spec.model_kwargs())
            .to(spec.device, spec.dtype)
            .eval(),
            spec,
        )
        self.mask_id = int(self.model.config.mask_index)
        self.window = int(spec.options.get("max_sequence_length") or 64)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        import torch

        ids = self.host.required(request, "token_ids")
        if not isinstance(ids, list) or not (1 <= len(ids) <= self.window):
            raise self.host.Error(f"XLM requires 1..{self.window} pretokenized token_ids")
        selected = [i for i, tok in enumerate(ids) if int(tok) == self.mask_id]
        if not selected:
            raise self.host.Error(f"XLM input must contain mask_index={self.mask_id}")
        tokens_cpu = torch.tensor([ids], dtype=torch.long)

        def run():
            with _TF32_LOCK:
                prev_m = torch.backends.cuda.matmul.allow_tf32
                prev_c = torch.backends.cudnn.allow_tf32
                try:
                    if self.spec.precision == "fp32":
                        torch.backends.cuda.matmul.allow_tf32 = False
                        torch.backends.cudnn.allow_tf32 = False
                    tokens = tokens_cpu.to(self.spec.device)
                    mask = torch.ones_like(tokens)
                    out = self.model(input_ids=tokens, attention_mask=mask).logits[0, selected].float()
                    return out.cpu().numpy()
                finally:
                    torch.backends.cuda.matmul.allow_tf32 = prev_m
                    torch.backends.cudnn.allow_tf32 = prev_c

        logits, model_ms = self.host.timed(run)
        obs = self.host.deferred_values(
            {"scored_sequences": 1, "logits_shape": list(logits.shape)},
            {"logits": logits},
        )
        return self.host.invocation(obs, model_ms)
