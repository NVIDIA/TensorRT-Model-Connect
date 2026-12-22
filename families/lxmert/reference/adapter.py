# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""LXMERT language-only encoder reference for ``encode`` (``text_to_token_features``)."""

from pathlib import Path
from typing import Any, Mapping


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        import torch
        from transformers import AutoTokenizer, LxmertModel

        class _LanguageEncoder(torch.nn.Module):
            def __init__(self, base: Any) -> None:
                super().__init__()
                self.embeddings = base.embeddings
                self.layers = base.encoder.layer

            def forward(self, ids: torch.Tensor) -> torch.Tensor:
                hidden = self.embeddings(ids, token_type_ids=torch.zeros_like(ids))
                for layer in self.layers:
                    hidden = layer(hidden, attention_mask=None)[0]
                return hidden[0]

        self.spec, self.host = spec, host
        self.tokenizer = AutoTokenizer.from_pretrained(spec.model, **spec.pretrained_kwargs())
        raw = LxmertModel.from_pretrained(spec.model, **spec.model_kwargs(), device_map=spec.device_map).eval()
        self.model = host.maybe_compile(_LanguageEncoder(raw).eval(), spec)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        import torch

        if request.get("token_ids") is not None:
            raw_ids = [int(t) for t in request["token_ids"]]
            if not raw_ids:
                raise self.host.Error("lxmert requires non-empty token_ids")
            ids = torch.tensor([raw_ids], dtype=torch.long, device=self.spec.device)
        else:
            ids = self.tokenizer(str(self.host.required(request, "prompt")), return_tensors="pt")["input_ids"].to(
                self.spec.device
            )

        output, model_ms = self.host.timed(lambda: self.model(ids))
        observation = self.host.tensor_observation(output, artifact_base)
        observation.update(dim=int(output.shape[-1]), values=output.float().flatten().tolist(), feature_kind="token")
        return self.host.invocation(observation, model_ms)
