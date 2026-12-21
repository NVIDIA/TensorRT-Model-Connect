# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
from safetensors.numpy import save_file

from families.videomt.config import VideomtConfig
from families.videomt.weights import expected_tensors, load


@pytest.mark.parametrize("invalid", ["half", "nan", "wrong_shape", "missing", "extra"])
def test_rejects_corrupt_inference_weights(tmp_path, invalid):
    config = VideomtConfig(
        image_size=16,
        patch_size=8,
        hidden_size=8,
        num_attention_heads=2,
        num_hidden_layers=2,
        num_queries=4,
        num_blocks=1,
        num_register_tokens=1,
        num_upscale_blocks=1,
        mlp_ratio=2,
        layer_norm_eps=1e-6,
        labels=("dog", "cat"),
        image_mean=(0.5, 0.5, 0.5),
        image_std=(0.25, 0.25, 0.25),
        rescale_factor=1 / 255,
    )
    tensors = {
        key: np.zeros(shape, dtype=np.float32)
        for key, (shape, _dtype) in expected_tensors(config).items()
    }
    key = "class_predictor.weight"
    mutations = {
        "half": np.zeros((3, 8), dtype=np.float16),
        "nan": np.full((3, 8), np.nan, dtype=np.float32),
        "wrong_shape": np.zeros((8, 3), dtype=np.float32),
    }
    save_file(tensors, tmp_path / "model.safetensors")
    assert set(load(tmp_path, config)) == tensors.keys()
    if invalid == "missing":
        del tensors[key]
    elif invalid == "extra":
        tensors["unexpected"] = np.zeros((1,), dtype=np.float32)
    else:
        tensors[key] = mutations[invalid]
    save_file(tensors, tmp_path / "model.safetensors")
    with pytest.raises(ValueError):
        load(tmp_path, config)
