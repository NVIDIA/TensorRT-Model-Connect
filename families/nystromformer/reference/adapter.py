# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native Transformers NystromformerForMaskedLM reference for ``token_scores``."""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Any, Mapping

_TF32_LOCK = threading.Lock()


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import AutoModelForMaskedLM, AutoTokenizer

        self.spec, self.host = spec, host
        self.tokenizer = AutoTokenizer.from_pretrained(spec.model, **spec.pretrained_kwargs())
        self.model = host.maybe_compile(
            AutoModelForMaskedLM.from_pretrained(
                spec.model, use_safetensors=False, **spec.model_kwargs()
            )
            .to(spec.device, spec.dtype)
            .eval(),
            spec,
        )
        self.window = int(spec.options.get("max_sequence_length") or 510)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        import torch

        raw_ids = request.get("token_ids")
        prompt = None if raw_ids is not None else str(self.host.required(request, "prompt"))

        def run():
            ids = list(raw_ids) if raw_ids is not None else self.tokenizer(prompt)["input_ids"]
            if not (1 <= len(ids) <= self.window):
                raise self.host.Error(f"Nystromformer requires 1..{self.window} tokens, got {len(ids)}")
            masked = [i for i, tok in enumerate(ids) if int(tok) == self.tokenizer.mask_token_id]
            selected = masked or list(range(len(ids)))
            with _TF32_LOCK:
                prev_m = torch.backends.cuda.matmul.allow_tf32
                prev_c = torch.backends.cudnn.allow_tf32
                try:
                    if self.spec.precision == "fp32":
                        torch.backends.cuda.matmul.allow_tf32 = False
                        torch.backends.cudnn.allow_tf32 = False
                    tokens = torch.tensor([ids], dtype=torch.long, device=self.spec.device)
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
