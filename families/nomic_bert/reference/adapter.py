# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Nomic-BERT's remote-code Transformers encoder for ``embed`` (``text_to_embedding``), as
tests/test_e2e.py runs it: applies the role prefix (``search_query: `` or ``search_document: ``)
and returns the unnormalized attention-masked mean of the final hidden states."""

from pathlib import Path
from typing import Any, Mapping

ROLE_PREFIXES = {"query": "search_query: ", "document": "search_document: "}


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import AutoModel, AutoTokenizer

        self.spec, self.host = spec, host
        pretrained = {**spec.pretrained_kwargs(), "trust_remote_code": True}
        self.tokenizer = AutoTokenizer.from_pretrained(spec.model, **pretrained)
        self.model = host.maybe_compile(AutoModel.from_pretrained(
            spec.model, **{**spec.model_kwargs(), "trust_remote_code": True}
        ).to(spec.device, spec.dtype).eval(), spec)
        self.max_length = int(spec.options.get("max_sequence_length") or 512)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        prompt = str(self.host.required(request, "prompt"))
        role = str(request.get("role") or "")
        if role not in ROLE_PREFIXES:
            raise ValueError(f"nomic_bert requires role in {sorted(ROLE_PREFIXES)}, got {role!r}")
        text = ROLE_PREFIXES[role] + prompt
        batch = self.tokenizer(
            text, return_tensors="pt", truncation=True, max_length=self.max_length
        ).to(self.spec.device)

        def run() -> Any:
            hidden = self.model(**batch).last_hidden_state[0]
            mask = batch["attention_mask"][0].unsqueeze(-1).to(hidden.dtype)
            return ((hidden * mask).sum(0) / mask.sum(0)).float()

        vector, model_ms = self.host.timed(run)
        observation = self.host.tensor_observation(vector, artifact_base)
        observation.update(dim=int(vector.shape[-1]), values=vector.cpu().tolist(), feature_kind="pooled")
        return self.host.invocation(observation, model_ms)
