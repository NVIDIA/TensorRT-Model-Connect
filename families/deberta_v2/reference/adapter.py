# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""DeBERTa v3's Transformers encoder for ``encode`` (``text_to_token_features``), as
tests/test_e2e.py runs it: explicitly frames tokens with ``[CLS]`` and ``[SEP]``
(matching TRTMC's runtime, since the checkpoint's tokenizer.json omits both), pads to
the bundle window, and returns every real token's hidden state flattened row-major."""

from pathlib import Path
from typing import Any, Mapping


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import AutoModel, AutoTokenizer

        self.spec, self.host = spec, host
        self.tokenizer = AutoTokenizer.from_pretrained(spec.model, **spec.pretrained_kwargs())
        self.model = host.maybe_compile(AutoModel.from_pretrained(
            spec.model, **spec.model_kwargs()
        ).to(spec.device, spec.dtype).eval(), spec)
        self.window = int(spec.options.get("max_sequence_length") or 256)
        self.pad_id = 0 if self.tokenizer.pad_token_id is None else int(self.tokenizer.pad_token_id)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        import torch

        prompt = str(self.host.required(request, "prompt"))
        body = self.tokenizer(
            prompt, add_special_tokens=False, truncation=True, max_length=self.window - 2
        )["input_ids"]
        ids = [int(self.tokenizer.cls_token_id), *body, int(self.tokenizer.sep_token_id)]
        padded = ids + [self.pad_id] * (self.window - len(ids))
        mask = [1] * len(ids) + [0] * (self.window - len(ids))
        tokens = torch.tensor([padded], device=self.spec.device)
        attention = torch.tensor([mask], device=self.spec.device)
        hidden, model_ms = self.host.timed(
            lambda: self.model(input_ids=tokens, attention_mask=attention).last_hidden_state[0, : len(ids)].float())
        observation = self.host.tensor_observation(hidden, artifact_base)
        observation.update(
            dim=int(hidden.shape[-1]), values=hidden.flatten().cpu().tolist(), feature_kind="token"
        )
        return self.host.invocation(observation, model_ms)
