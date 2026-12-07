# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from families.deplot.model import DEFAULT_PROMPT, required_shapes, resolve_config


def _config():
    return {
        "model_type": "pix2struct",
        "vision_config": {
            "hidden_size": 32,
            "d_ff": 48,
            "d_kv": 8,
            "num_attention_heads": 4,
            "num_hidden_layers": 2,
            "patch_embed_hidden_size": 48,
            "seq_len": 32,
        },
        "text_config": {
            "hidden_size": 32,
            "d_ff": 48,
            "d_kv": 8,
            "num_heads": 4,
            "num_layers": 2,
            "vocab_size": 73,
            "tie_word_embeddings": False,
        },
    }


def test_config_preserves_pix2struct_gated_activation_and_independent_head():
    config = resolve_config(_config())
    assert config["vision_config"]["dense_act_fn"] == "gelu_new"
    assert config["text_config"]["tie_word_embeddings"] is False
    assert DEFAULT_PROMPT == "Generate underlying data table of the figure below:"
    shapes = required_shapes(config)
    assert shapes["encoder.embeddings.patch_projection.weight"] == (32, 48)
    assert shapes["decoder.layer.0.self_attention.attention.relative_attention_bias.weight"] == (
        32,
        4,
    )


def test_config_rejects_different_math_and_invalid_geometry():
    raw = _config()
    raw["text_config"]["tie_word_embeddings"] = True
    with pytest.raises(NotImplementedError, match="separate"):
        resolve_config(raw)
    raw = _config()
    raw["vision_config"]["hidden_size"] = 0
    with pytest.raises(ValueError, match="hidden_size"):
        resolve_config(raw)
