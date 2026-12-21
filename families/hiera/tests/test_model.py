# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import json

import numpy as np
import pytest

from families.hiera.model import build, resolve, unroll_indices
from tensorrt_model_connect import BuildRequest


def test_unrolling_preserves_nested_spatial_pool_groups():
    np.testing.assert_array_equal(
        unroll_indices(4, 4, 2), [0, 2, 8, 10, 1, 3, 9, 11, 4, 6, 12, 14, 5, 7, 13, 15]
    )
    np.testing.assert_array_equal(np.sort(unroll_indices(56, 56)), np.arange(3136))
    with pytest.raises(ValueError):
        unroll_indices(6, 6, 2)


def _config(root):
    cfg = {
        "model_type": "hiera",
        "architectures": ["HieraModel"],
        "query_stride": [2, 2],
        "masked_unit_size": [8, 8],
        "num_query_pool": 3,
        "patch_size": [7, 7],
        "patch_stride": [4, 4],
        "patch_padding": [3, 3],
        "depths": [1, 2, 7, 2],
        "num_heads": [1, 2, 4, 8],
        "masked_unit_attention": [True, True, False, False],
        "image_size": [224, 224],
        "embed_dim": 96,
        "embed_dim_multiplier": 2.0,
        "hidden_size": 768,
        "layer_norm_eps": 1e-6,
    }
    processor = {
        "crop_size": {"height": 224, "width": 224},
        "size": {"shortest_edge": 256},
        "resample": 3,
        "image_mean": [0.485, 0.456, 0.406],
        "image_std": [0.229, 0.224, 0.225],
    }
    (root / "config.json").write_text(json.dumps(cfg))
    (root / "preprocessor_config.json").write_text(json.dumps(processor))
    return cfg, processor


def test_processor_retains_native_crop_and_width(tmp_path):
    _config(tmp_path)
    _, runtime = resolve(tmp_path)
    assert runtime["input_image_h"] == runtime["input_image_w"] == 224
    assert runtime["shortest_edge"] == 256
    assert runtime["hidden_size"] == 768


@pytest.mark.parametrize(
    "changes",
    [
        {"num_query_pool": 2},
        {"query_stride": [1, 1]},
        {"hidden_act": "relu"},
        {"hidden_size": 384},
        {"layer_norm_eps": 0},
    ],
)
def test_graph_semantic_changes_are_rejected(tmp_path, changes):
    cfg, _ = _config(tmp_path)
    cfg.update(changes)
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    with pytest.raises((ValueError, NotImplementedError)):
        resolve(tmp_path)


@pytest.mark.parametrize(
    "changes",
    [
        {"precision": "fp16"},
        {"backend": "trt_rtx"},
        {"task": "image_to_class_scores"},
        {"quantization": "fp8"},
        {"max_batch_size": 2},
        {"dynamic_kv_cache": True},
        {"max_sequence_length": 32},
    ],
)
def test_unsupported_requests_fail_before_loading_checkpoint(tmp_path, changes):
    request = BuildRequest(
        tmp_path, tmp_path / "model.bundle", "hiera", "image_to_pooled_features", "fp32"
    )
    with pytest.raises((ValueError, NotImplementedError)):
        build(replace(request, **changes), None)
