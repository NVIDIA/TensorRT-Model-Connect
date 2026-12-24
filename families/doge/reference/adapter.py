# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Doge original-checkpoint token-feature reference for ``encode`` (``text_to_token_features``)."""

from pathlib import Path
from typing import Any, Mapping


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import AutoModelForCausalLM

        self.spec, self.host = spec, host
        raw = AutoModelForCausalLM.from_pretrained(
            spec.model, **spec.model_kwargs(), attn_implementation="eager", device_map=spec.device_map
        ).eval()
        self.model = host.maybe_compile(raw.model.eval(), spec)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        import torch

        raw_ids = [int(t) for t in self.host.required(request, "token_ids")]
        if not raw_ids:
            raise self.host.Error("doge requires non-empty token_ids")
        input_ids = torch.tensor([raw_ids], dtype=torch.long, device=self.spec.device)
        mask = torch.ones_like(input_ids)
        output, model_ms = self.host.timed(
            lambda: self.model(input_ids=input_ids, attention_mask=mask, use_cache=False).last_hidden_state[0]
        )
        observation = self.host.tensor_observation(output, artifact_base)
        observation.update(dim=int(output.shape[-1]), values=output.float().flatten().tolist(), feature_kind="token")
        return self.host.invocation(observation, model_ms)
