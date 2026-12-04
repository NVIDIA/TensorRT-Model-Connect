# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Autoformer's Transformers model for ``solve`` (``series_to_point_forecast``), running on
``spec.device`` and ``spec.dtype`` with the same calendar features as tests/reference.py."""

from pathlib import Path
from typing import Any, Mapping

import numpy as np


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import AutoformerForPrediction

        self.spec, self.host = spec, host
        self.model = host.maybe_compile(
            AutoformerForPrediction.from_pretrained(spec.model, **spec.model_kwargs())
            .to(spec.device, spec.dtype)
            .eval(),
            spec,
        )

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        import torch

        values = np.asarray(self.host.required(request, "past_values"), dtype=np.float32).reshape(-1)
        raw_mask = request.get("observed_mask")
        observed = (
            np.ones_like(values, dtype=np.float32)
            if raw_mask is None
            else np.asarray(raw_mask, dtype=np.float32).reshape(-1)
        )
        series_id = int(self.host.required(request, "series_id"))
        last_month = int(self.host.required(request, "last_month"))
        series_age = int(self.host.required(request, "series_age"))
        past_length = len(values)
        horizon = int(self.model.config.prediction_length)
        offset = np.arange(1 - past_length, horizon + 1, dtype=np.int64)
        months = ((last_month - 1 + offset) % 12) / 11 - 0.5
        age = np.log10(series_age + offset.astype(np.float64) + 1)
        device, dtype = self.spec.device, self.spec.dtype
        time = torch.tensor(np.column_stack((months, age))[None], dtype=dtype, device=device)
        past = torch.tensor(np.where(observed, values, 0)[None], dtype=dtype, device=device)
        mask = torch.tensor(observed[None], dtype=dtype, device=device)
        static = torch.tensor([[series_id]], dtype=torch.long, device=device)
        future_zeros = torch.zeros((1, horizon), dtype=dtype, device=device)

        def _forward():
            prediction = self.model(
                past_values=past,
                past_time_features=time[:, :past_length],
                past_observed_mask=mask,
                static_categorical_features=static,
                future_time_features=time[:, past_length:],
                future_values=future_zeros,
                use_cache=False,
            )
            distribution = self.model.output_distribution(
                prediction.params, loc=prediction.loc, scale=prediction.scale
            )
            return distribution.mean.reshape(horizon, 1).float()

        output, model_ms = self.host.timed(_forward)
        return self.host.invocation(
            self.host.tensor_observation(output.cpu().numpy(), artifact_base, inline=True),
            model_ms,
        )
