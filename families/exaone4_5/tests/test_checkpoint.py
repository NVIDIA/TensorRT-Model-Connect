# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint headers establish an exact native BF16 weight contract."""

import json

import ml_dtypes
import numpy as np
import pytest
from safetensors.numpy import save_file

from families.exaone4_5.checkpoint import Checkpoint
from families.exaone4_5.config import ModelConfig

from .test_config import checkpoint_config


def test_validates_all_headers_before_exposing_native_weights(tmp_path):
    data = checkpoint_config()
    data["text_config"].update(
        hidden_size=8, intermediate_size=16, num_attention_heads=2, num_key_value_heads=1
    )
    data["vision_config"].update(
        hidden_size=8, out_hidden_size=8, num_heads=2, num_key_value_heads=1, intermediate_size=16
    )
    data["text_config"]["vocab_size"] = data["vocab_size"] = 80
    config = ModelConfig.from_dict(data)
    expected = Checkpoint.expected(config)
    assert expected["model.language_model.layers.0.self_attn.k_proj.weight"] == (4, 8)
    assert expected["model.visual.blocks.0.attn.qkv.weight"] == (16, 8)
    assert expected["model.visual.patch_embed.proj.weight"] == (8, 3, 2, 14, 14)
    weights = {name: np.zeros(shape, dtype=ml_dtypes.bfloat16) for name, shape in expected.items()}
    shard = "model-00001-of-00001.safetensors"
    index = {"weight_map": dict.fromkeys(weights, shard)}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    save_file(weights, tmp_path / shard)
    loaded = Checkpoint(tmp_path, config)
    assert loaded.get("lm_head.weight").dtype == np.dtype(ml_dtypes.bfloat16)
    weights["lm_head.weight"] = np.zeros((81, 8), dtype=ml_dtypes.bfloat16)
    save_file(weights, tmp_path / shard)
    with pytest.raises(ValueError, match="lm_head.weight"):
        Checkpoint(tmp_path, config)


def test_shard_path_cannot_escape_checkpoint(tmp_path):
    config = ModelConfig.from_dict(checkpoint_config())
    index = {"weight_map": {"lm_head.weight": "../outside.safetensors"}}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    with pytest.raises(ValueError, match="shard"):
        Checkpoint(tmp_path, config)
