# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native Transformers RoBERTa PreLayerNorm masked-vocabulary scores."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import AutoModelForMaskedLM, AutoTokenizer

        self.spec, self.host = spec, host
        self.tokenizer = AutoTokenizer.from_pretrained(spec.model, **spec.pretrained_kwargs())
        self.model = host.maybe_compile(
            AutoModelForMaskedLM.from_pretrained(spec.model, **spec.model_kwargs())
            .to(spec.device, spec.dtype)
            .eval(),
            spec,
        )

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        import torch

        def run():
            raw_ids = request.get("token_ids")
            if raw_ids is None:
                prompt = self.host.required(request, "prompt")
                inputs = self.tokenizer(prompt, return_tensors="pt").to(self.spec.device)
            else:
                if not isinstance(raw_ids, list) or not raw_ids or any(
                    isinstance(token, bool) or not isinstance(token, int) or token < 0
                    for token in raw_ids
                ):
                    raise self.host.Error("token_ids must be a nonempty array of nonnegative integers")
                inputs = {"input_ids": torch.tensor([raw_ids], dtype=torch.long, device=self.spec.device)}
            positions = (inputs["input_ids"][0] == self.tokenizer.mask_token_id).nonzero().flatten()
            if not positions.numel():
                raise self.host.Error("input must contain at least one mask token")
            logits = self.model(**inputs).logits[0, positions].float().cpu().numpy()
            return logits, positions.cpu().tolist()

        (logits, positions), model_ms = self.host.timed(run)
        observation = self.host.deferred_values(
            {"scored_sequences": 1, "logits_shape": list(logits.shape)},
            {"logits": logits},
        )
        observation["positions"] = [{"token_index": position} for position in positions]
        return self.host.invocation(observation, model_ms)
