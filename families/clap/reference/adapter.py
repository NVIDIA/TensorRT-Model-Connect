# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CLAP's Transformers text encoder for ``embed`` (``text_to_embedding``), as
tests/test_e2e.py runs it: calls ``ClapModel.get_text_features(**inputs)`` to produce
the 512-d L2-normalized text embedding."""

from pathlib import Path
from typing import Any, Mapping


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import AutoTokenizer, ClapModel

        self.spec, self.host = spec, host
        self.tokenizer = AutoTokenizer.from_pretrained(spec.model, **spec.pretrained_kwargs())
        self.model = host.maybe_compile(ClapModel.from_pretrained(
            spec.model, **spec.model_kwargs(), attn_implementation="eager"
        ).to(spec.device, spec.dtype).eval(), spec)
        self.max_length = int(spec.options.get("max_sequence_length") or 128)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        import torch

        prompt = str(self.host.required(request, "prompt"))
        batch = self.tokenizer(
            prompt, return_tensors="pt", truncation=True, max_length=self.max_length
        ).to(self.spec.device)

        def run() -> Any:
            out = self.model.get_text_features(**batch)
            vector = out if torch.is_tensor(out) else out.pooler_output
            return vector[0].float()

        output, model_ms = self.host.timed(run)
        observation = self.host.tensor_observation(output, artifact_base)
        observation.update(dim=int(output.shape[-1]), values=output.cpu().tolist(), feature_kind="pooled")
        return self.host.invocation(observation, model_ms)
