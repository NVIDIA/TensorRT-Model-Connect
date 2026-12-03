# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import numpy as np
import pytest

from families.mpt.config import (
    MptConfig,
    attention_constants,
    parse_config,
    sequence_limit,
    weight_shapes,
)


def checkpoint_config():
    return {
        "model_type": "mpt",
        "architectures": ["MPTForCausalLM"],
        "torch_dtype": "float32",
        "d_model": 128,
        "expansion_ratio": 4,
        "n_heads": 2,
        "n_layers": 1,
        "max_seq_len": 2048,
        "vocab_size": 50432,
        "norm_type": "low_precision_layernorm",
        "learned_pos_emb": True,
        "no_bias": True,
        "eos_token_id": 0,
        "attn_config": {
            "alibi": True,
            "alibi_bias_max": 8,
            "attn_type": "multihead_attention",
            "attn_impl": "torch",
            "qk_ln": False,
            "prefix_lm": False,
            "attn_uses_sequence_id": False,
            "clip_qkv": None,
            "softmax_scale": None,
        },
    }


def test_remote_config_has_no_position_table():
    config = parse_config(checkpoint_config())
    assert config == MptConfig(128, 2, 1, 512, 2048, 50432, 8, 0)
    assert "transformer.wpe.weight" not in weight_shapes(config)
    assert weight_shapes(config)["transformer.blocks.0.attn.Wqkv.weight"] == (384, 128)


@pytest.mark.parametrize("change", [{"n_heads": True}, {"n_heads": 3}, {"eos_token_id": -1}])
def test_rejects_invalid_integer_configuration(change):
    with pytest.raises(ValueError):
        parse_config(checkpoint_config() | change)


def test_rejects_prefix_lm_checkpoint():
    raw = checkpoint_config()
    raw["attn_config"]["prefix_lm"] = True
    with pytest.raises(ValueError, match="prefix_lm"):
        parse_config(raw)


def test_non_power_of_two_alibi_order_and_causal_mask():
    config = replace(parse_config(checkpoint_config()), heads=3)
    distances, scale = attention_constants(config, 3)
    bias = distances * scale
    slopes = np.array([2.0**-4, 2.0**-8, 2.0**-2], dtype=np.float32)
    assert bias.dtype == np.float32
    np.testing.assert_array_equal(bias[:, 2, 0], -2 * slopes)
    np.testing.assert_array_equal(bias[:, 2, 1], -slopes)
    np.testing.assert_array_equal(bias[:, 0, 0], 0)
    assert np.isneginf(bias[:, 0, 1:]).all()


@pytest.mark.parametrize("bad", [{"embedding_fraction": True}, {"layer_norm_epsilon": 1e-4}])
def test_rejects_unsupported_floating_point_values(bad):
    with pytest.raises(ValueError, match=next(iter(bad))):
        parse_config(checkpoint_config() | bad)


def test_context_default_and_explicit_zero():
    config = parse_config(checkpoint_config())
    assert sequence_limit(config, None) == config.context
    with pytest.raises(ValueError, match="max_sequence_length"):
        sequence_limit(config, 0)


def test_alibi_storage_does_not_repeat_distances_per_head():
    config = replace(parse_config(checkpoint_config()), heads=128)
    distances, slopes = attention_constants(config, config.context)
    assert distances.shape == (1, 2048, 2048)
    assert slopes.shape == (128, 1, 1)
    assert distances.nbytes + slopes.nbytes == 4 * (2048**2 + 128)
    assert distances[0, -1, 0] == -2047
    assert np.isneginf(distances[0, 0, -1])


@pytest.mark.parametrize("key,value", [("sliding_window_size", 128), ("rope", True)])
def test_rejects_alternate_attention_architecture(key, value):
    raw = checkpoint_config()
    raw["attn_config"][key] = value
    with pytest.raises(ValueError, match=key):
        parse_config(raw)


def test_rejects_alternate_ffn():
    raw = checkpoint_config() | {"ffn_config": {"ffn_type": "mptmlp", "ffn_act_fn": "gelu_new"}}
    with pytest.raises(ValueError, match="ffn_config"):
        parse_config(raw)


@pytest.mark.parametrize(
    "key", ["qk_gn", "attn_logit_softcapping", "final_logit_softcapping", "block_overrides"]
)
def test_rejects_unimplemented_options(key):
    raw = checkpoint_config()
    target = raw["attn_config"] if key in ("qk_gn", "attn_logit_softcapping") else raw
    target[key] = 42
    with pytest.raises(ValueError, match=key):
        parse_config(raw)
