# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""BigBird's Transformers reference for ``masked_positions``
(``text_prediction_positions_to_token_scores``), matching families/big_bird/tests/test_e2e.py."""

from pathlib import Path
from typing import Any, Mapping


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import BigBirdForPreTraining

        self.spec, self.host = spec, host
        self.model = host.maybe_compile(BigBirdForPreTraining.from_pretrained(
            spec.model, **spec.model_kwargs(), attn_implementation="eager"
        ).to(spec.device, spec.dtype).eval(), spec)

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        import torch

        token_ids = torch.tensor([list(self.host.required(request, "token_ids"))], dtype=torch.long, device=self.spec.device)
        attention_mask = torch.tensor([list(self.host.required(request, "attention_mask"))], dtype=torch.long, device=self.spec.device)
        segment_ids = torch.tensor([list(self.host.required(request, "segment_ids"))], dtype=torch.long, device=self.spec.device)
        positions = list(self.host.required(request, "prediction_positions"))
        logits, model_ms = self.host.timed(
            lambda: self.model(
                input_ids=token_ids, attention_mask=attention_mask, token_type_ids=segment_ids
            ).prediction_logits[0, positions].float()
        )
        arr_out = logits.cpu().numpy()
        return self.host.invocation(self.host.deferred_values({
            "scored_sequences": 1,
            "logits_shape": list(arr_out.shape),
        }, {"logits": arr_out}), model_ms)
