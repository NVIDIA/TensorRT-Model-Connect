# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest


def published_config():
    return {
        "model_type": "persimmon",
        "architectures": ["PersimmonForCausalLM"],
        "hidden_size": 4096,
        "intermediate_size": 16384,
        "num_attention_heads": 64,
        "num_hidden_layers": 36,
        "num_key_value_heads": 64,
        "max_position_embeddings": 16384,
        "vocab_size": 262144,
        "rope_theta": 25000.0,
        "rope_scaling": None,
        "torch_dtype": "bfloat16",
        "tie_word_embeddings": False,
        "hidden_act": "relu2",
        "qk_layernorm": True,
        "bos_token_id": 71013,
        "eos_token_id": 71013,
        "layer_norm_eps": 1e-5,
    }


def test_config_matches_legacy_rotary_defaults():
    from families.persimmon.config import PersimmonConfig

    config = PersimmonConfig.from_json(published_config())
    assert config.head_dim == 64
    assert config.rotary_width == 32
    assert config.theta == 25000.0
    assert config.capacity == 16384


@pytest.mark.parametrize(
    "field, value",
    [
        ("num_key_value_heads", 8),
        ("hidden_size", 4096.0),
        ("qk_layernorm", 1),
        ("layer_norm_eps", float("nan")),
        ("partial_rotary_factor", 0.015625),
        ("tie_word_embeddings", True),
        ("rope_scaling", {}),
        ("vocab_size", 1),
        ("torch_dtype", "float16"),
    ],
)
def test_rejects_configuration_outside_supported_topology(field, value):
    from families.persimmon.config import PersimmonConfig

    with pytest.raises(ValueError, match=field):
        PersimmonConfig.from_json({**published_config(), field: value})


@pytest.mark.parametrize("field, fallback", [("bos_token_id", 1), ("eos_token_id", 2)])
def test_absent_boundary_id_uses_transformers_default(field, fallback):
    from families.persimmon.config import PersimmonConfig

    raw = published_config()
    raw.pop(field)
    assert getattr(PersimmonConfig.from_json(raw), field.split("_")[0]) == fallback
