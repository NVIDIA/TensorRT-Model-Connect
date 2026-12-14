# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import numpy as np
import pytest
from safetensors.numpy import save_file

from families.deepseek_vl_hybrid import checkpoint


def test_expected_shapes_distinguish_fusion_branches():
    shapes = checkpoint.expected_shapes()
    assert shapes["lm_head.weight"] == (102400, 4096)
    assert shapes["model.language_model.embed_tokens.weight"] == (102400, 4096)
    assert shapes["model.vision_model.vision_model.embeddings.position_embedding.weight"] == (
        576,
        1024,
    )
    assert shapes["model.high_res_vision_neck.conv1.weight"] == (256, 768, 1, 1)
    assert shapes["model.high_res_vision_proj.conv2.weight"] == (1024, 512, 3, 3)
    assert shapes["model.aligner.high_res_vision_proj.weight"] == (2048, 1024)
    assert sum(np.prod(shape, dtype=np.int64) for shape in shapes.values()) == 7_331_390_721


@pytest.fixture
def shards(tmp_path, monkeypatch):
    monkeypatch.setattr(checkpoint, "expected_shapes", lambda: {"x": (2,), "y": (2,)})
    for name in ("x", "y"):
        save_file({name: np.array([1, 2], dtype=np.float16)}, tmp_path / f"{name}.safetensors")
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": {"x": "x.safetensors", "y": "y.safetensors"}}))
    return tmp_path, index


def test_shards_are_checked_and_selected(shards):
    directory, _ = shards
    files = checkpoint.validate_checkpoint(directory)
    weights = checkpoint.load_weights(files, ("y",))
    assert list(weights) == ["y"]
    np.testing.assert_array_equal(weights["y"], [1, 2])
    assert weights["y"].dtype == np.float16


def test_reject_shard_outside_checkpoint(shards):
    directory, index = shards
    index.write_text(json.dumps({"weight_map": {"x": "../x.safetensors", "y": "y.safetensors"}}))
    with pytest.raises(ValueError, match="shard name"):
        checkpoint.validate_checkpoint(directory)


@pytest.mark.parametrize("value", [np.zeros(3, dtype=np.float16), np.zeros(2, dtype=np.float32)])
def test_reject_incompatible_tensor_header(shards, value):
    directory, _ = shards
    save_file({"y": value}, directory / "y.safetensors")
    with pytest.raises(ValueError, match="incompatible shape or storage type"):
        checkpoint.validate_checkpoint(directory)
