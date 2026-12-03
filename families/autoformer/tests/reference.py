# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent Transformers forward pass for the point-forecast oracle."""

import numpy as np


def forecast(model, values, observed, series_id, last_month, series_age):
    import torch

    past_length = len(values)
    horizon = model.config.prediction_length
    offset = np.arange(1 - past_length, horizon + 1, dtype=np.int64)
    months = ((last_month - 1 + offset) % 12) / 11 - 0.5
    age = np.log10(series_age + offset.astype(np.float64) + 1)
    time = torch.tensor(np.column_stack((months, age))[None], dtype=torch.float32)
    past = torch.tensor(np.where(observed, values, 0)[None], dtype=torch.float32)
    with torch.inference_mode():
        prediction = model(
            past_values=past,
            past_time_features=time[:, :past_length],
            past_observed_mask=torch.tensor(observed[None], dtype=torch.float32),
            static_categorical_features=torch.tensor([[series_id]]),
            future_time_features=time[:, past_length:],
            # Forward uses future_values to select the decoder. The decoder
            # sees only observed-history lags and a zero seasonal extension.
            future_values=torch.zeros((1, horizon), dtype=torch.float32),
            use_cache=False,
        )
        distribution = model.output_distribution(
            prediction.params, loc=prediction.loc, scale=prediction.scale
        )
        return distribution.mean.reshape(horizon, 1).numpy()
