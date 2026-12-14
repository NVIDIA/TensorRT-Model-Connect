# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GTE's remote-code Transformers encoder for ``embed`` (``text_to_embedding``), as
tests/test_e2e.py runs it: rebuilds non-persistent rotary buffers after loading and
returns the unnormalized CLS token hidden state (row 0)."""

from pathlib import Path
from typing import Any, Mapping


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.spec, self.host = spec, host
        pretrained = {**spec.pretrained_kwargs(), "trust_remote_code": True}
        self.tokenizer = AutoTokenizer.from_pretrained(spec.model, **pretrained)
        model = AutoModel.from_pretrained(spec.model, **{**spec.model_kwargs(), "trust_remote_code": True})
        if hasattr(model, "embeddings") and hasattr(model.embeddings, "_init_rope"):
            model.embeddings._init_rope(model.config)
            model.embeddings.register_buffer(
                "position_ids",
                torch.arange(model.config.max_position_embeddings),
                persistent=False,
            )
        self.model = host.maybe_compile(model.to(spec.device, spec.dtype).eval(), spec)
        self.max_length = int(spec.options.get("max_sequence_length") or 512)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        prompt = str(self.host.required(request, "prompt"))
        batch = self.tokenizer(
            prompt, return_tensors="pt", truncation=True, max_length=self.max_length
        ).to(self.spec.device)
        vector, model_ms = self.host.timed(lambda: self.model(**batch).last_hidden_state[0, 0].float())
        observation = self.host.tensor_observation(vector, artifact_base)
        observation.update(dim=int(vector.shape[-1]), values=vector.cpu().tolist(), feature_kind="pooled")
        return self.host.invocation(observation, model_ms)
