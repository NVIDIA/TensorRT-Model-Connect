# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math

import pytest

from families.helium.config import read_config, tensor_shapes


BASE = {"model_type": "helium", "architectures": ["HeliumForCausalLM"]}


def test_reference_defaults_and_swiglu_inventory():
    config = read_config(BASE, None)
    assert (config.width, config.intermediate, config.heads, config.head_dim) == (
        2560,
        7040,
        20,
        128,
    )
    assert (config.bos, config.eos, config.theta, config.epsilon) == (1, 2, 100000.0, 1e-8)
    shapes = tensor_shapes(config)
    assert shapes["model.layers.23.mlp.gate_proj.weight"] == (7040, 2560)
    assert sum(math.prod(shape) for shape in shapes.values()) == 2_172_643_840


@pytest.mark.parametrize(
    "update",
    [
        {"tie_word_embeddings": True},
        {"num_key_value_heads": 4},
        {"head_dim": 127},
        {"rope_scaling": {"type": "linear", "factor": 2.0}},
        {"rms_norm_eps": 0},
        {"attention_bias": 0},
        {"hidden_size": 2560.0},
        {"eos_token_id": [2]},
    ],
)
def test_rejects_unsupported_topology(update):
    with pytest.raises(ValueError):
        read_config(BASE | update, None)


def test_context_budget():
    assert read_config(BASE, 128).capacity == 128
    with pytest.raises(ValueError, match="max_sequence_length"):
        read_config(BASE, 4097)
