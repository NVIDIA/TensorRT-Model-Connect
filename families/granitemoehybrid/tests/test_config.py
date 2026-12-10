# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from families.granitemoehybrid.config import parse_config


def checkpoint_config():
    return {
        "model_type": "granitemoehybrid",
        "architectures": ["GraniteMoeHybridForCausalLM"],
        "layer_types": ["mamba", "attention", "mamba"],
        "hidden_size": 32,
        "shared_intermediate_size": 64,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "num_hidden_layers": 3,
        "max_position_embeddings": 512,
        "vocab_size": 257,
        "eos_token_id": 256,
        "mamba_expand": 2,
        "mamba_n_heads": 4,
        "mamba_d_head": 16,
        "mamba_n_groups": 1,
        "mamba_d_state": 8,
        "mamba_d_conv": 4,
        "num_local_experts": 0,
        "num_experts_per_tok": 0,
        "position_embedding_type": "nope",
        "tie_word_embeddings": True,
        "rms_norm_eps": 1e-5,
    }


def test_derived_dimensions():
    cfg = parse_config(checkpoint_config())
    assert cfg.head_dim == 8
    assert cfg.kv_width == 16
    assert cfg.mamba_inner == 64
    assert cfg.conv_width == 80
    assert cfg.layer_types == ("mamba", "attention", "mamba")


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("hidden_size", 32.0),
        ("num_key_value_heads", 3),
        ("layer_types", ["mamba", "attention", "ssm"]),
        ("num_local_experts", False),
        ("num_experts_per_tok", 1),
        ("mamba_n_heads", 3),
        ("mamba_n_groups", 2),
        ("mamba_proj_bias", True),
        ("attention_bias", True),
        ("position_embedding_type", "rope"),
        ("rms_norm_eps", 1e-100),
        ("residual_multiplier", float("inf")),
        ("logits_scaling", 0),
        ("eos_token_id", 257),
    ],
)
def test_rejects_configurations_the_engine_cannot_run(key, value):
    with pytest.raises(ValueError):
        parse_config(checkpoint_config() | {key: value})


def test_missing_expert_count_uses_reference_default():
    config = checkpoint_config()
    del config["num_local_experts"]
    with pytest.raises(ValueError, match="num_local_experts"):
        parse_config(config)


def test_omitted_dimensions_use_transformers_defaults():
    config = checkpoint_config()
    for key in (
        "hidden_size",
        "shared_intermediate_size",
        "num_attention_heads",
        "num_key_value_heads",
        "max_position_embeddings",
        "vocab_size",
        "eos_token_id",
        "mamba_expand",
        "mamba_n_heads",
        "mamba_d_head",
        "mamba_d_state",
        "mamba_d_conv",
        "num_hidden_layers",
    ):
        del config[key]
    config["layer_types"] = ["mamba"] * 31 + ["attention"]
    cfg = parse_config(config)
    assert (cfg.hidden_size, cfg.shared_intermediate_size, cfg.vocab_size) == (4096, 1024, 32000)
    assert (cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim) == (32, 32, 128)
    assert (cfg.mamba_n_heads, cfg.mamba_d_head, cfg.mamba_d_state, cfg.mamba_d_conv) == (
        128,
        64,
        256,
        4,
    )
    assert (cfg.max_position_embeddings, cfg.eos_token_id, len(cfg.layer_types)) == (2048, 2, 32)


def test_explicit_auto_mamba_head_and_null_kv_heads_follow_reference():
    cfg = parse_config(checkpoint_config() | {"mamba_d_head": "auto", "num_key_value_heads": None})
    assert cfg.mamba_d_head == 16
    assert cfg.num_key_value_heads == cfg.num_attention_heads == 4


def test_omitted_layer_types_resolve_to_unsupported_mamba_only_default():
    config = checkpoint_config()
    del config["layer_types"]
    with pytest.raises(ValueError, match="attention and Mamba"):
        parse_config(config)


@pytest.mark.parametrize("limit", [[0.001, 0.1], [0, 0.1], None, [False, float("inf")]])
def test_unsupported_time_step_limits_are_rejected(limit):
    with pytest.raises(ValueError, match="time_step_limit"):
        parse_config(checkpoint_config() | {"time_step_limit": limit})


def test_explicit_unbounded_time_step_limit_matches_the_default():
    assert parse_config(checkpoint_config() | {"time_step_limit": [0, float("inf")]}) == (
        parse_config(checkpoint_config())
    )
