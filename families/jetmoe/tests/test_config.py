# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from families.jetmoe.config import read_config, tensor_shapes


def _checkpoint():
    return {
        "model_type": "jetmoe",
        "architectures": ["JetMoEForCausalLM"],
        "hidden_size": 2048,
        "ffn_hidden_size": 5632,
        "num_hidden_layers": 24,
        "num_layers": 24,
        "kv_channels": 128,
        "num_attention_heads": 32,
        "num_key_value_heads": 16,
        "n_positions": 4096,
        "vocab_size": 32000,
        "moe_num_experts": 8,
        "moe_top_k": 2,
        "tie_word_embeddings": True,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "glu": True,
    }


def test_native_checkpoint_tensor_inventory():
    config = read_config(_checkpoint(), requested_capacity=256)
    shapes = tensor_shapes(config)
    assert config.capacity == 256
    assert config.n_heads == 32
    assert shapes["model.layers.0.self_attention.experts.input_linear.weight"] == (8, 2048, 2048)
    assert shapes["model.layers.0.self_attention.kv_proj.weight"] == (4096, 2048)
    assert shapes["model.layers.0.mlp.input_linear.weight"] == (8, 11264, 2048)
    assert shapes["model.layers.23.mlp.output_linear.weight"] == (8, 2048, 5632)
    assert "lm_head.weight" not in shapes
    from math import prod

    assert sum(prod(shape) for shape in shapes.values()) == 8_522_237_952


@pytest.mark.parametrize(
    "overrides",
    [
        {"num_hidden_layers": 12},
        {"num_attention_heads": 16},
        {"moe_top_k": True},
        {"num_experts_per_tok": 1},
        {"kv_channels": 127},
        {"glu": False},
        {"tie_word_embeddings": False},
        {"rope_scaling": {"type": "linear", "factor": 2}},
        {"rms_norm_eps": float("nan")},
    ],
)
def test_unsupported_topology_is_rejected(overrides):
    with pytest.raises(ValueError):
        read_config(_checkpoint() | overrides, requested_capacity=256)


def test_transformers_architecture_spelling():
    raw = _checkpoint() | {"architectures": ["JetMoeForCausalLM"]}
    assert read_config(raw, requested_capacity=None).capacity == 4096
