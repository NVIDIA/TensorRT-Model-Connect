# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""TimesFM 2.5 Transformers reference for ``solve`` (``time_series_forecast``)."""

from pathlib import Path
from typing import Any, Mapping

import numpy as np


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        from transformers import TimesFm2_5ModelForPrediction

        self.spec, self.host = spec, host
        self.model = host.maybe_compile(
            TimesFm2_5ModelForPrediction.from_pretrained(
                spec.model, **spec.model_kwargs(), attn_implementation="eager", device_map=spec.device_map
            ).eval(),
            spec,
        )
        self.capacity = int(spec.options.get("max_sequence_length", 128))

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        import torch

        values = np.asarray(self.host.required(request, "past_values"), dtype=np.float32).reshape(-1)
        if values.size == 0 or not np.isfinite(values).all():
            raise self.host.Error("timesfm2_5 requires a finite non-empty past_values series")
        past = torch.from_numpy(values).to(device=self.spec.device, dtype=self.spec.dtype)
        horizon = int(self.model.config.horizon_length)

        def forward() -> Any:
            output = self.model(past_values=[past], forecast_context_len=self.capacity)
            return output.mean_predictions[0, :horizon].reshape(horizon, 1).float()

        prediction, model_ms = self.host.timed(forward)
        return self.host.invocation(
            self.host.tensor_observation(prediction.cpu().numpy(), artifact_base, inline=True),
            model_ms,
        )
