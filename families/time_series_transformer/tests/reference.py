# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Independent Transformers CPU oracle for the conditional-mean forecast."""

import numpy as np


def forecast(root, request, *, trust_remote_code=False):
    import torch
    from transformers import TimeSeriesTransformerForPrediction

    model, loading = TimeSeriesTransformerForPrediction.from_pretrained(
        root,
        local_files_only=True,
        trust_remote_code=trust_remote_code,
        use_safetensors=True,
        dtype=torch.float32,
        attn_implementation="eager",
        output_loading_info=True,
    )
    for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        assert not loading.get(key), (key, loading[key])
    model.eval()

    def floating(name):
        return torch.tensor([request[name]], dtype=torch.float32, device="cpu")

    values = floating("past_values")
    observed = floating("observed_mask") if "observed_mask" in request else torch.ones_like(values)
    categories = torch.tensor([request["static_categorical_features"]], dtype=torch.long)
    with torch.inference_mode():
        inputs, loc, scale, static = model.model.create_network_inputs(
            values,
            floating("past_time_features"),
            static_categorical_features=categories,
            static_real_features=floating("static_real_features"),
            past_observed_mask=observed,
        )
        memory = model.model.encoder(inputs_embeds=inputs).last_hidden_state
        history = (values - loc) / scale
        future = floating("future_time_features")
        features = torch.cat([static[:, None].expand(-1, future.shape[1], -1), future], dim=-1)
        points = []
        for length in range(1, model.config.prediction_length + 1):
            lags = model.model.get_lagged_subsequences(history, length, shift=1)
            prefix = torch.cat([lags.flatten(2), features[:, :length]], dim=-1)
            decoder = model.model.decoder(
                inputs_embeds=prefix, encoder_hidden_states=memory, use_cache=False
            )
            parameters = model.parameter_projection(decoder.last_hidden_state[:, -1:])
            mean = model.output_distribution(parameters, loc=loc, scale=scale).mean
            points.append(mean.item())
            history = torch.cat([history, (mean - loc) / scale], dim=1)
    return np.asarray(points, dtype=np.float32)
