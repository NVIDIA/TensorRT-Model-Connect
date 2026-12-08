# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The pinned checkpoint uses bias-free, untied NoPE attention and gated DeltaNet."""

import pytest

from families.olmo_hybrid.checkpoint import expected_tensors
from families.olmo_hybrid.config import ModelConfig


@pytest.fixture
def tiny():
    return {
        "model_type": "olmo_hybrid",
        "architectures": ["OlmoHybridForCausalLM"],
        "hidden_size": 16,
        "intermediate_size": 32,
        "vocab_size": 257,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "hidden_act": "silu",
        "max_position_embeddings": 128,
        "attention_bias": False,
        "attention_dropout": 0.0,
        "tie_word_embeddings": False,
        "layer_types": ["linear_attention", "full_attention"],
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 2,
        "linear_key_head_dim": 4,
        "linear_value_head_dim": 8,
        "linear_conv_kernel_dim": 4,
        "linear_allow_neg_eigval": True,
        "rms_norm_eps": 1e-6,
        "eos_token_id": 256,
        "rope_parameters": {"rope_theta": None},
    }


def test_mixed_checkpoint_contract(tiny):
    cfg = ModelConfig.from_dict(tiny)
    assert cfg.head_dim == 8
    assert cfg.recurrent_shape == (2, 4, 8)
    assert cfg.conv_width == 32
    weights = expected_tensors(cfg)
    assert weights["model.layers.0.linear_attn.k_conv1d.weight"] == (8, 1, 4)
    assert weights["model.layers.0.linear_attn.v_conv1d.weight"] == (16, 1, 4)
    assert weights["model.layers.0.linear_attn.o_norm.weight"] == (8,)
    assert weights["model.layers.1.self_attn.q_norm.weight"] == (16,)
    assert "model.layers.0.post_feedforward_layernorm.weight" not in weights
    assert "model.layers.1.input_layernorm.weight" not in weights


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("rope_parameters", {"rope_theta": 10000}),
        ("rms_norm_eps", float("inf")),
        ("rms_norm_eps", float("nan")),
        ("rms_norm_eps", 1e-50),
        ("linear_key_head_dim", True),
        ("linear_num_key_heads", 3),
        ("num_key_value_heads", 1),
        ("eos_token_id", 257),
        ("bos_token_id", 0),
        ("layer_types", ["sliding_attention", "full_attention"]),
    ],
)
def test_unsupported_checkpoint_contract(tiny, field, value):
    tiny[field] = value
    with pytest.raises(ValueError):
        ModelConfig.from_dict(tiny)
