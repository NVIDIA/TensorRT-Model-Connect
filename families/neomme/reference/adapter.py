# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native Transformers NeoMMEForMaskedLM reference for ``token_scores``."""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Any, Mapping

_TF32_LOCK = threading.Lock()


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import NeoMMEForMaskedLM, NeoMMEProcessor

        self.spec, self.host = spec, host
        self.processor = NeoMMEProcessor.from_pretrained(spec.model, **spec.pretrained_kwargs())
        self.model = host.maybe_compile(
            NeoMMEForMaskedLM.from_pretrained(
                spec.model, **spec.model_kwargs(), attn_implementation="eager"
            )
            .to(spec.device, spec.dtype)
            .eval(),
            spec,
        )
        self.window = int(spec.options.get("max_sequence_length") or 512)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        import torch

        prompt = str(self.host.required(request, "prompt"))
        mask_id = int(self.processor.tokenizer.mask_token_id)

        def run():
            inputs = self.processor(text=[prompt], return_tensors="pt")
            ids = inputs["input_ids"][0].tolist()
            if not (1 <= len(ids) <= self.window):
                raise self.host.Error(f"NeoMME requires 1..{self.window} tokens, got {len(ids)}")
            masked = [i for i, tok in enumerate(ids) if int(tok) == mask_id]
            selected = masked or list(range(len(ids)))
            with _TF32_LOCK:
                prev_m = torch.backends.cuda.matmul.allow_tf32
                prev_c = torch.backends.cudnn.allow_tf32
                try:
                    if self.spec.precision == "fp32":
                        torch.backends.cuda.matmul.allow_tf32 = False
                        torch.backends.cudnn.allow_tf32 = False
                    batch = {k: v.to(self.spec.device) for k, v in inputs.items()}
                    out = self.model(**batch).logits[0, selected].float()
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
