# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import json

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest
from families.ernie4_5.model import build, geometry, rotary_tables


def test_explicit_head_dimension_is_preserved():
    config = {"model_type": "ernie4_5", "hidden_size": 1024, "num_attention_heads": 16,
              "num_key_value_heads": 2, "head_dim": 128, "num_hidden_layers": 18,
              "vocab_size": 103424, "intermediate_size": 3072,
              "max_position_embeddings": 131072, "hidden_act": "silu"}
    assert geometry(config) == (2048, 256)
    assert geometry(config)[0] != config["hidden_size"]
    with pytest.raises(ValueError, match="divisible"):
        geometry({**config, "num_key_value_heads": 3})


def test_rotary_tables_match_upstream():
    import torch
    from transformers import Ernie4_5Config
    from transformers.models.ernie4_5.modeling_ernie4_5 import Ernie4_5RotaryEmbedding

    config = Ernie4_5Config(hidden_size=1024, num_attention_heads=16, num_key_value_heads=2,
                           head_dim=128, rope_theta=500000.0)
    rotary = Ernie4_5RotaryEmbedding(config)
    positions = torch.arange(128).reshape(1, -1)
    cos, sin = rotary(torch.zeros(1, 128, 128), positions)
    actual = rotary_tables(128, 128, 500000.0)
    np.testing.assert_allclose(actual[0], cos.numpy()[0], atol=2e-6, rtol=2e-6)
    np.testing.assert_allclose(actual[1], sin.numpy()[0], atol=2e-6, rtol=2e-6)


def test_unsupported_profiles_fail_before_weights(tmp_path):
    request = BuildRequest(tmp_path, tmp_path / "out.bundle", "ernie4_5", "text_continuation", "fp32")
    for update in ({"precision": "bf16"}, {"task": "encoding"}, {"tensor_parallel_size": 2},
                   {"max_batch_size": 2}, {"dynamic_kv_cache": True}, {"quantization": "fp8"}):
        with pytest.raises((ValueError, NotImplementedError)):
            build(replace(request, **update), None)


def test_reject_wrong_model_type(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "llama"}))
    with pytest.raises(ValueError, match="model_type"):
        build(BuildRequest(tmp_path, tmp_path / "out.bundle", "ernie4_5", "text_continuation", "fp32"), None)
