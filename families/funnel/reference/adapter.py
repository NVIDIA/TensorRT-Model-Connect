# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Funnel Transformer fixed-window padded encoder reference for ``encode`` (``text_to_token_features``)."""

from pathlib import Path
from typing import Any, Mapping


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import AutoTokenizer, FunnelModel

        self.spec, self.host = spec, host
        self.tokenizer = AutoTokenizer.from_pretrained(spec.model, **spec.pretrained_kwargs())
        self.model = host.maybe_compile(
            FunnelModel.from_pretrained(spec.model, **spec.model_kwargs(), device_map=spec.device_map).eval(),
            spec,
        )
        self.capacity = int(spec.options.get("max_sequence_length", 64))
        pad_id = getattr(self.model.config, "pad_token_id", None)
        self.pad_id = 0 if pad_id is None else int(pad_id)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        import torch

        if request.get("token_ids") is not None:
            raw_ids = [int(t) for t in request["token_ids"]]
        else:
            raw_ids = list(
                self.tokenizer(str(self.host.required(request, "prompt")), truncation=True, max_length=self.capacity)[
                    "input_ids"
                ]
            )
        length = len(raw_ids)
        if length == 0 or length > self.capacity:
            raise self.host.Error(f"funnel token count {length} outside [1, {self.capacity}]")
        padded = raw_ids + [self.pad_id] * (self.capacity - length)
        mask = [1] * length + [0] * (self.capacity - length)
        input_ids = torch.tensor([padded], dtype=torch.long, device=self.spec.device)
        attention_mask = torch.tensor([mask], dtype=torch.long, device=self.spec.device)

        output, model_ms = self.host.timed(
            lambda: self.model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[0, :length]
        )
        observation = self.host.tensor_observation(output, artifact_base)
        observation.update(dim=int(output.shape[-1]), values=output.float().flatten().tolist(), feature_kind="token")
        return self.host.invocation(observation, model_ms)
