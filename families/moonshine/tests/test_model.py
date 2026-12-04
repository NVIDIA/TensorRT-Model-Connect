# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest
from families.moonshine.model import build, feature_length, geometry, rotary_tables


def test_frontend_valid_lengths_and_partial_rotary_geometry():
    assert feature_length(894) == 0
    assert feature_length(895) == 1
    assert feature_length(256000) == 665
    config = {"model_type": "moonshine", "hidden_size": 288, "intermediate_size": 1152,
              "vocab_size": 32768, "encoder_num_hidden_layers": 6, "decoder_num_hidden_layers": 6,
              "encoder_num_attention_heads": 8, "decoder_num_attention_heads": 8,
              "max_position_embeddings": 194}
    assert geometry(config) == 288
    for factor in (0.75, 0.0, 2.0):
        with pytest.raises(ValueError, match="rotary width"):
            geometry({**config, "partial_rotary_factor": factor})
    with pytest.raises(NotImplementedError, match="equal query"):
        geometry({**config, "encoder_num_key_value_heads": 2})


def test_rotary_matches_checkpoint_reference():
    import torch
    from transformers import MoonshineConfig
    from transformers.models.moonshine.modeling_moonshine import MoonshineRotaryEmbedding

    config = MoonshineConfig(hidden_size=288, encoder_num_attention_heads=8, decoder_num_attention_heads=8)
    config.update({"num_attention_heads": 8})
    rotary = MoonshineRotaryEmbedding(config)
    cos, sin = rotary(torch.zeros(1, 665, 288), torch.arange(665).reshape(1, -1))
    actual = rotary_tables(665, 32, 10000.0)
    for native, upstream in zip(actual, (cos, sin)):
        expected = np.repeat(upstream.numpy()[0, :, :16], 2, axis=-1)
        np.testing.assert_allclose(native, expected, atol=2e-6, rtol=2e-6)


def test_unsupported_profiles_fail_before_weights(tmp_path):
    request = BuildRequest(tmp_path, tmp_path / "out.bundle", "moonshine", "transcription", "fp32")
    for update in ({"precision": "bf16"}, {"task": "text_generation"}, {"tensor_parallel_size": 2},
                   {"max_batch_size": 2}, {"dynamic_kv_cache": True}, {"quantization": "fp8"}):
        with pytest.raises((ValueError, NotImplementedError)):
            build(replace(request, **update), None)
