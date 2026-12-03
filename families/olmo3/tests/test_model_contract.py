# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from families.olmo3.checkpoint import expected_tensors
from families.olmo3.config import ModelConfig
from families.olmo3.rope import rope_tables


def config(**overrides):
    data = {
        "model_type": "olmo3",
        "architectures": ["Olmo3ForCausalLM"],
        "hidden_size": 32,
        "intermediate_size": 64,
        "vocab_size": 256,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "num_hidden_layers": 2,
        "layer_types": ["sliding_attention", "full_attention"],
        "sliding_window": 4,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 32,
        "rope_theta": 500000.0,
        "rope_scaling": {
            "rope_type": "yarn",
            "factor": 8.0,
            "attention_factor": 1.2079441541679836,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            "original_max_position_embeddings": 8,
        },
        "eos_token_id": 2,
        "pad_token_id": 0,
        "attention_bias": False,
        "hidden_act": "silu",
        "tie_word_embeddings": False,
    }
    data.update(overrides)
    return ModelConfig.from_dict(data)


def test_checkpoint_geometry():
    cfg = config()
    shapes = expected_tensors(cfg)
    names = "model.layers.0.self_attn."
    assert cfg.head_dim == 8
    assert shapes[names + "q_norm.weight"] == (32,)
    assert shapes[names + "k_norm.weight"] == (16,)
    assert shapes[names + "o_proj.weight"] == (32, 32)
    assert shapes["model.layers.0.post_feedforward_layernorm.weight"] == (32,)
    assert "model.layers.0.input_layernorm.weight" not in shapes


@pytest.mark.parametrize(
    "overrides",
    [
        {"hidden_size": 32.0},
        {"num_key_value_heads": 3},
        {"num_attention_heads": 32},
        {"layer_types": ["full_attention"]},
        {"layer_types": ["sliding_attention", "hybrid"]},
        {"sliding_window": None},
        {"rms_norm_eps": float("inf")},
        {"rms_norm_eps": 1e-100},
        {"tie_word_embeddings": 0},
        {"eos_token_id": 256},
    ],
)
def test_rejects_unsupported_geometry(overrides):
    with pytest.raises(ValueError):
        config(**overrides)


def test_yarn_scales_both_tables():
    cfg = config()
    cos, sin = rope_tables(cfg, cfg.max_position_embeddings)
    assert cos.shape == sin.shape == (32, 4)
    np.testing.assert_allclose(cos[0], cfg.attention_factor, rtol=1e-6)
    np.testing.assert_array_equal(sin[0], np.zeros(4))
    np.testing.assert_allclose(cos**2 + sin**2, cfg.attention_factor**2, rtol=1e-6)
    # The slowest frequency is interpolated rather than the unscaled RoPE frequency.
    radians = 31 / (cfg.rope_factor * cfg.rope_theta**0.75)
    assert sin[-1, -1] == pytest.approx(cfg.attention_factor * np.sin(radians), rel=1e-6)


def test_checkpoint_rejects_wrong_storage_and_shape(tmp_path):
    from safetensors.numpy import save_file

    from families.olmo3.checkpoint import BF16, load_weights

    cfg = config()
    shapes = expected_tensors(cfg)
    file = tmp_path / "model.safetensors"
    weights = {name: np.zeros(shape, dtype=BF16) for name, shape in shapes.items()}
    save_file(weights, file)
    loaded = load_weights(tmp_path, cfg, BF16)
    assert set(loaded) == set(weights)
    assert loaded["lm_head.weight"].dtype == BF16

    name = "model.layers.0.self_attn.k_norm.weight"
    weights[name] = np.zeros((cfg.head_dim,), dtype=BF16)
    save_file(weights, file)
    with pytest.raises(ValueError, match="k_norm"):
        load_weights(tmp_path, cfg, BF16)
    weights[name] = np.zeros(shapes[name], dtype=np.float32)
    save_file(weights, file)
    with pytest.raises(ValueError, match="BF16"):
        load_weights(tmp_path, cfg, BF16)


def test_rejects_unknown_yarn_keys():
    model = config()
    with pytest.raises(ValueError, match="mscale"):
        config(
            rope_scaling={
                "rope_type": "yarn", "factor": model.rope_factor, "mscale": 2,
                "attention_factor": model.attention_factor,
                "beta_fast": model.beta_fast, "beta_slow": model.beta_slow,
                "original_max_position_embeddings": model.original_max_position_embeddings,
            }
        )


@pytest.mark.parametrize("field,value", [("normalizer", {}), ("post_processor", {}), ("version", "2.0")])
def test_tokenizer_rejects_layout_the_runtime_cannot_load(tmp_path, field, value):
    import json

    from families.olmo3.tokenizer import _WORD_REGEX, byte_tokens, validated_tokenizer

    path = tmp_path / "tokenizer.json"
    vocab = dict(zip(sorted(byte_tokens()), range(256), strict=True))
    data = {
        "version": "1.0", "normalizer": None, "post_processor": None,
        "padding": None, "truncation": None, "added_tokens": [],
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {"type": "Split", "behavior": "Removed", "invert": True, "pattern": {"Regex": _WORD_REGEX}},
                {"type": "ByteLevel", "add_prefix_space": False, "use_regex": False, "trim_offsets": True},
            ],
        },
        "decoder": {"type": "ByteLevel", "add_prefix_space": True, "use_regex": True, "trim_offsets": True},
        "model": {
            "type": "BPE", "dropout": None, "vocab": vocab, "merges": [], "fuse_unk": False,
            "byte_fallback": False, "unk_token": None, "ignore_merges": False,
            "continuing_subword_prefix": "", "end_of_word_suffix": "",
        },
    }
    path.write_text(json.dumps(data), encoding="utf-8")
    assert validated_tokenizer(path, 256)
    data[field] = value
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match=field):
        validated_tokenizer(path, 256)
