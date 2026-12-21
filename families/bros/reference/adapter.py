# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""BROS's Transformers document-encoding reference for ``encode_document_tokens``
(``document_tokens_to_token_and_pooled_features``), matching families/bros/tests/test_e2e.py."""

from pathlib import Path
from typing import Any, Mapping

LEGACY_KEY_MAPPING = {
    "embeddings.bbox_projection.weight": "bbox_embeddings.bbox_projection.weight",
    "embeddings.bbox_sinusoid_emb.x_pos_emb.inv_freq": "bbox_embeddings.bbox_sinusoid_emb.x_pos_emb.inv_freq",
    "embeddings.bbox_sinusoid_emb.y_pos_emb.inv_freq": "bbox_embeddings.bbox_sinusoid_emb.y_pos_emb.inv_freq",
}


def _optional_token_inputs(request: Mapping[str, Any], token_count: int, error: type[Exception]):
    for key in ("attention_mask", "token_type_ids"):
        if key not in request:
            continue
        values = request[key]
        if not isinstance(values, (list, tuple)):
            raise error(f"{key} must be an array")
        if values:
            if len(values) != token_count:
                raise error(f"{key} must have one value per token")
            yield key, values


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import BrosModel

        self.spec, self.host = spec, host
        self.model = host.maybe_compile(
            BrosModel.from_pretrained(spec.model, key_mapping=LEGACY_KEY_MAPPING, **spec.model_kwargs())
            .to(spec.device, spec.dtype)
            .eval(),
            spec,
        )

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        import torch

        token_ids = list(self.host.required(request, "token_ids"))
        boxes = list(self.host.required(request, "boxes"))
        inputs: dict[str, Any] = {
            "input_ids": torch.tensor([token_ids], dtype=torch.long, device=self.spec.device),
            "bbox": torch.tensor([boxes], dtype=self.spec.dtype, device=self.spec.device),
        }
        for key, values in _optional_token_inputs(request, len(token_ids), self.host.Error):
            inputs[key] = torch.tensor([values], dtype=torch.long, device=self.spec.device)
        output, model_ms = self.host.timed(lambda: self.model(**inputs))
        tokens = output.last_hidden_state[0].detach().float().cpu().numpy()
        pooled = output.pooler_output[0].detach().float().cpu().numpy()
        return self.host.invocation(
            self.host.deferred_values(
                {"encoded_documents": 1, "shape": [int(tokens.shape[0]), int(tokens.shape[1])]},
                {"values": tokens, "pooled_features": pooled},
            ),
            model_ms,
        )
