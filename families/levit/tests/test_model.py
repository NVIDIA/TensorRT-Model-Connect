# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import json

import numpy as np
import pytest

from families.levit.model import attention_indices, build, resolve
from tensorrt_model_connect import BuildRequest


def test_absolute_offsets_preserve_spatial_bias_slots():
    np.testing.assert_array_equal(
        attention_indices(2), [[0, 1, 2, 3], [1, 0, 3, 2], [2, 3, 0, 1], [3, 2, 1, 0]]
    )
    downsampled = attention_indices(3, 2)
    assert downsampled.shape == (4, 9)
    np.testing.assert_array_equal(downsampled[0], np.arange(9))
    np.testing.assert_array_equal(downsampled[-1], np.arange(8, -1, -1))


def _config(root):
    cfg = {
        "model_type": "levit",
        "architectures": ["LevitForImageClassificationWithTeacher"],
        "image_size": 224,
        "hidden_sizes": [128, 256, 384],
        "depths": [2, 3, 4],
        "key_dim": [16, 16, 16],
        "num_attention_heads": [4, 6, 8],
        "attention_ratio": [2, 2, 2],
        "mlp_ratio": [2, 2, 2],
        "down_ops": [["Subsample", 16, 8, 4, 2, 2], ["Subsample", 16, 16, 4, 2, 2], [""]],
    }
    processor = {
        "size": 224,
        "resample": 3,
        "image_mean": [0.485, 0.456, 0.406],
        "image_std": [0.229, 0.224, 0.225],
    }
    (root / "config.json").write_text(json.dumps(cfg))
    (root / "preprocessor_config.json").write_text(json.dumps(processor))
    return cfg, processor


def test_processor_retains_levit_shortest_edge_rule(tmp_path):
    _config(tmp_path)
    _, runtime = resolve(tmp_path)
    assert runtime["input_image_h"] == runtime["input_image_w"] == 224
    assert runtime["shortest_edge"] == 256


@pytest.mark.parametrize(
    "changes", [{"do_center_crop": False}, {"resample": 2}, {"image_std": [1, 0, 1]}]
)
def test_processor_rejects_semantic_changes(tmp_path, changes):
    _, processor = _config(tmp_path)
    processor.update(changes)
    (tmp_path / "preprocessor_config.json").write_text(json.dumps(processor))
    with pytest.raises((ValueError, NotImplementedError)):
        resolve(tmp_path)


@pytest.mark.parametrize(
    "changes",
    [
        {"precision": "fp16"},
        {"backend": "trt_rtx"},
        {"task": "image_to_token_features"},
        {"quantization": "fp8"},
        {"max_batch_size": 2},
        {"dynamic_kv_cache": True},
        {"max_sequence_length": 32},
    ],
)
def test_unsupported_requests_fail_before_loading_checkpoint(tmp_path, changes):
    request = BuildRequest(
        tmp_path, tmp_path / "model.bundle", "levit", "image_to_class_scores", "fp32"
    )
    with pytest.raises((ValueError, NotImplementedError)):
        build(replace(request, **changes), None)
