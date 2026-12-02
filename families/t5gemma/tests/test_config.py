# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from families.t5gemma.config import parse_config, parse_json_object
from families.t5gemma.weights import weight_layout


@pytest.fixture
def module_config():
    return {
        "model_type": "t5_gemma_module",
        "hidden_size": 32,
        "intermediate_size": 64,
        "vocab_size": 128,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "num_hidden_layers": 2,
        "layer_types": ["sliding_attention", "full_attention"],
        "sliding_window": 8,
        "hidden_activation": "gelu_pytorch_tanh",
        "max_position_embeddings": 64,
        "query_pre_attn_scalar": 8,
        "rms_norm_eps": 1e-6,
        "attn_logit_softcapping": 50.0,
        "rope_theta": 10000.0,
    }


def config_for(module):
    return {
        "architectures": ["T5GemmaForConditionalGeneration"],
        "model_type": "t5gemma",
        "is_encoder_decoder": True,
        "encoder": module,
        "decoder": {
            **module,
            "is_decoder": True,
            "hidden_size": 24,
            "cross_attention_hidden_size": module["hidden_size"],
            "final_logit_softcapping": 30.0,
        },
        "pad_token_id": 0,
    }


def test_separate_embeddings_and_compact_cross_projection(module_config):
    config = parse_config(
        config_for(module_config), {"bos_token_id": 2, "eos_token_id": [1, 107]}, 32
    )
    layout = weight_layout(config)
    assert config.decoder_start == 2
    assert config.eos == (1, 107)
    assert layout["model.encoder.embed_tokens.weight"] == (128, 32)
    assert layout["model.decoder.embed_tokens.weight"] == (128, 24)
    assert layout["model.decoder.layers.0.cross_attn.k_proj.weight"] == (16, 32)
    assert layout["model.decoder.layers.0.cross_attn.q_proj.weight"] == (32, 24)
    assert layout["model.decoder.layers.0.cross_attn.o_proj.weight"] == (24, 32)
    assert "lm_head.out_proj.weight" not in layout


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("attention_bias", True),
        ("hidden_activation", "relu"),
        ("head_dim", 7),
        ("num_key_value_heads", 3),
        ("num_hidden_layers", 3),
        ("layer_types", ["linear_attention", "full_attention"]),
        ("rope_scaling", {"rope_type": "linear", "factor": 2}),
        ("rms_norm_eps", float("nan")),
        ("rms_norm_eps", 1e-60),
        ("attn_logit_softcapping", 1e40),
        ("sliding_window", 2**32),
        ("rope_theta", 1e-37),
    ],
)
def test_reject_unsupported_module_geometry(module_config, field, value):
    with pytest.raises(ValueError, match=field):
        parse_config(
            config_for({**module_config, field: value}), {"bos_token_id": 2, "eos_token_id": 1}, 32
        )


@pytest.mark.parametrize("explicit_null", [False, True])
def test_softcap_defaults_are_distinct_from_explicit_null(module_config, explicit_null):
    raw = config_for(module_config)
    for side in ("encoder", "decoder"):
        raw[side].pop("attn_logit_softcapping", None)
        if explicit_null:
            raw[side]["attn_logit_softcapping"] = None
    raw["decoder"].pop("final_logit_softcapping")
    if explicit_null:
        raw["decoder"]["final_logit_softcapping"] = None
    config = parse_config(raw, {"bos_token_id": 2, "eos_token_id": 1}, 32)
    expected_attention = None if explicit_null else 50.0
    assert config.encoder.attention_cap == config.decoder.attention_cap == expected_attention
    assert config.logit_cap == (None if explicit_null else 30.0)


@pytest.mark.parametrize(
    "text",
    (b"[]", b"false", b'{"decoder":{"field":1,"field":2}}'),
)
def test_config_json_requires_objects_and_rejects_duplicate_keys(text):
    with pytest.raises(ValueError):
        parse_json_object(text)


def test_cross_attention_width_requires_an_integer(module_config):
    raw = config_for(module_config)
    raw["decoder"]["cross_attention_hidden_size"] = float(module_config["hidden_size"])
    with pytest.raises(ValueError, match="cross_attention_hidden_size"):
        parse_config(raw, {"bos_token_id": 2, "eos_token_id": 1}, 32)


def test_eos_ids_are_deduplicated_in_checkpoint_order(module_config):
    cfg = parse_config(
        config_for(module_config), {"bos_token_id": 2, "eos_token_id": [7, 1, 7] * 129}, 32
    )
    assert cfg.eos == (7, 1)
