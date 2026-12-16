# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib

from families.recurrent_gemma.config import GemmaConfig


def test_shapes_follow_config_and_distinguish_temporal_block_types():
    module = importlib.import_module("families.recurrent_gemma.weights")
    shapes = module.tensor_shapes(
        GemmaConfig.parse(
            {
                "model_type": "recurrent_gemma",
                "hidden_size": 16,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "num_hidden_layers": 3,
                "intermediate_size": 48,
                "vocab_size": 32,
            }
        )
    )
    assert shapes["model.embed_tokens.weight"] == (32, 16)
    assert shapes["model.layers.0.temporal_block.rg_lru.input_gate_weight"] == (2, 8, 8)
    assert shapes["model.layers.1.temporal_block.conv_1d.weight"] == (16, 1, 4)
    assert shapes["model.layers.2.temporal_block.k_proj.weight"] == (8, 16)
    assert shapes["model.layers.2.mlp_block.down_proj.weight"] == (16, 24)
    assert "model.layers.2.temporal_block.conv_1d.weight" not in shapes
    assert "lm_head.weight" not in shapes
