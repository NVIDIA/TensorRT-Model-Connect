# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
from safetensors.numpy import save_file

from families.fuyu.checkpoint import BF16, FuyuWeights, expected_shapes
from families.fuyu.config import FuyuConfig


def test_original_checkpoint_header_layout_and_bfloat16(tmp_path):
    config = FuyuConfig(16, 20, 2, 1, 32, 64, 2, 1, 2, 3, 1e-5, 25000, 4)
    shapes = expected_shapes(config)
    head = "language_model.lm_head.weight"
    fused = "language_model.model.layers.0.self_attn.query_key_value.weight"
    assert shapes[head] == (32, 16)
    assert shapes[fused] == (48, 16)
    assert shapes["vision_embed_tokens.weight"] == (16, 12)
    tensors = {name: np.ones(shape, dtype=BF16) for name, shape in shapes.items()}
    path = tmp_path / "model.safetensors"
    save_file(tensors, path)
    assert np.array_equal(FuyuWeights(tmp_path, config)[fused], np.ones((48, 16), dtype=BF16))

    tensors[fused] = tensors[fused].astype(np.float16)
    save_file(tensors, path)
    with pytest.raises(ValueError, match="query_key_value"):
        FuyuWeights(tmp_path, config)
    tensors[fused] = np.ones((16, 48), dtype=BF16)
    save_file(tensors, path)
    with pytest.raises(ValueError, match="query_key_value"):
        FuyuWeights(tmp_path, config)
