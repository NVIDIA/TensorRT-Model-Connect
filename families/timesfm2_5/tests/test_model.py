# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest
from families.timesfm2_5.model import build, geometry, load_weights, rotary_tables


def test_geometry_and_rotary_positions():
    import torch
    from transformers import TimesFm2_5Config
    from transformers.models.timesfm2_5.modeling_timesfm2_5 import TimesFm2_5RotaryEmbedding

    config = TimesFm2_5Config()
    assert geometry(config.to_dict()) == 1280
    rotary = TimesFm2_5RotaryEmbedding(config)
    positions = torch.arange(-16, 16).reshape(1, -1)
    cos, sin = rotary(torch.zeros(1, 32, 1280), positions)
    actual = rotary_tables(16, 80, 10000.0)
    np.testing.assert_allclose(actual[0], cos.numpy()[0], atol=2e-6, rtol=2e-6)
    np.testing.assert_allclose(actual[1], sin.numpy()[0], atol=2e-6, rtol=2e-6)
    with pytest.raises(ValueError, match="model_type"):
        geometry({**config.to_dict(), "model_type": "timesfm"})


def test_checkpoint_ff_names_and_required_query_norm(tmp_path):
    from safetensors.torch import save_file
    from transformers import TimesFm2_5Config, TimesFm2_5ModelForPrediction

    config = TimesFm2_5Config(hidden_size=16, num_attention_heads=2, num_key_value_heads=2,
        head_dim=8, num_hidden_layers=1, intermediate_size=24, horizon_length=4, context_length=16,
        patch_length=4, output_quantile_len=8)
    state = {name.replace(".mlp.fc1.", ".mlp.ff0.").replace(".mlp.fc2.", ".mlp.ff1."): tensor
             for name, tensor in TimesFm2_5ModelForPrediction(config).state_dict().items()}
    save_file(state, tmp_path / "model.safetensors")
    weights = load_weights(tmp_path, config.to_dict())
    assert weights["model.layers.0.mlp.fc1.weight"].shape == (24, 16)
    del state["model.layers.0.self_attn.q_norm.weight"]
    save_file(state, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="q_norm.weight"):
        load_weights(tmp_path, config.to_dict())


def test_unsupported_profiles_fail_before_weights(tmp_path):
    request = BuildRequest(tmp_path, tmp_path / "out.bundle", "timesfm2_5", "time_series_forecast", "fp32")
    for update in ({"precision": "int8"}, {"task": "encoding"}, {"tensor_parallel_size": 2},
                   {"max_batch_size": 2}, {"dynamic_kv_cache": True}, {"quantization": "fp8"}):
        with pytest.raises((ValueError, NotImplementedError)):
            build(replace(request, **update), None)


@pytest.mark.parametrize("precision", ["fp16", "bf16"])
def test_half_precision_forecast_graph(precision):
    from families.timesfm2_5.tests.math_check import check_forecast_graph

    check_forecast_graph(precision)
