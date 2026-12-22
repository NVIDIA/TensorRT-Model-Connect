# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reformer Enwik8 byte-level greedy reference adapter for ``generate`` (``text_continuation``)."""

from pathlib import Path
from typing import Any, Mapping


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import ReformerModelWithLMHead

        self.spec, self.host = spec, host
        self.model = host.maybe_compile(
            ReformerModelWithLMHead.from_pretrained(
                spec.model, **spec.model_kwargs(), device_map=spec.device_map
            ).eval(),
            spec,
        )

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        import torch

        raw_ids = [int(t) for t in self.host.required(request, "token_ids")]
        if not raw_ids:
            raise self.host.Error("reformer requires non-empty token_ids")
        input_ids = torch.tensor([raw_ids], dtype=torch.long, device=self.spec.device)
        limit = int(request.get("max_new_tokens", 16))
        output, model_ms = self.host.timed(
            lambda: self.model.generate(input_ids=input_ids, do_sample=False, max_new_tokens=limit)
        )
        ids = output[0, len(raw_ids) :].tolist()
        raw_bytes = bytes(t - 2 for t in ids if 2 <= t < 258)
        text = raw_bytes.decode("utf-8", errors="replace")
        return self.host.invocation({"text": text, "token_ids": ids, "output_tokens": len(ids)}, model_ms)
