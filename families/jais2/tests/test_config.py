# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from families.jais2.config import read_config, tensor_shapes


def checkpoint_config():
    return {
        "model_type": "jais2",
        "architectures": ["Jais2ForCausalLM"],
        "hidden_size": 8,
        "intermediate_size": 32,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 2,
        "num_hidden_layers": 1,
        "vocab_size": 256,
        "max_position_embeddings": 32,
        "bos_token_id": 0,
        "eos_token_id": 1,
        "hidden_act": "relu2",
        "attention_bias": True,
        "mlp_bias": True,
        "layer_norm_eps": 1e-5,
        "rope_theta": 500000.0,
    }


def test_checkpoint_has_affine_norms_and_biased_projections():
    cfg = read_config(checkpoint_config(), 24)
    shapes = tensor_shapes(cfg)
    assert cfg.capacity == 24
    assert shapes["model.norm.bias"] == (8,)
    assert shapes["model.layers.0.post_attention_layernorm.bias"] == (8,)
    assert shapes["model.layers.0.self_attn.q_proj.bias"] == (8,)
    assert shapes["model.layers.0.self_attn.k_proj.bias"] == (4,)
    assert shapes["model.layers.0.mlp.up_proj.bias"] == (32,)
    assert "lm_head.bias" not in shapes


@pytest.mark.parametrize(
    ("field", "value"),
    [("attention_bias", False), ("rope_scaling", {"factor": 2}), ("head_dim", 3)],
)
def test_config_rejects_unsupported_topology(field, value):
    with pytest.raises(ValueError, match=field):
        read_config({**checkpoint_config(), field: value}, None)
