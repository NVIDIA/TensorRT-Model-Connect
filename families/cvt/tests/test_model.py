# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import json

import pytest

from families.cvt.model import build, resolve
from tensorrt_model_connect import BuildRequest


def _checkpoint_config(root):
    cfg = {
        "model_type": "cvt",
        "architectures": ["CvtForImageClassification"],
        "num_stages": 3,
        "cls_token": [False, False, True],
        "embed_dim": [64, 192, 384],
        "depth": [1, 2, 10],
        "num_heads": [1, 3, 6],
        "stride_kv": [2, 2, 2],
        "patch_sizes": [7, 3, 3],
        "patch_stride": [4, 2, 2],
        "patch_padding": [2, 1, 1],
        "padding_q": [1, 1, 1],
        "padding_kv": [1, 1, 1],
        "mlp_ratio": [4, 4, 4],
        "qkv_bias": [True, True, True],
    }
    processor = {
        "size": 224,
        "crop_pct": 0.875,
        "resample": 3,
        "image_mean": [0.485, 0.456, 0.406],
        "image_std": [0.229, 0.224, 0.225],
    }
    (root / "config.json").write_text(json.dumps(cfg))
    (root / "preprocessor_config.json").write_text(json.dumps(processor))
    return cfg, processor


def test_processor_retains_shortest_edge_crop_not_whole_image_squash(tmp_path):
    _checkpoint_config(tmp_path)
    _, runtime = resolve(tmp_path)
    assert runtime["shortest_edge"] == 256
    assert runtime["input_image_h"] == runtime["input_image_w"] == 224


@pytest.mark.parametrize(
    "mutation", [{"crop_pct": 0}, {"image_std": [1, 0, 1]}, {"resample": 2}, {"do_resize": False}]
)
def test_processor_rejects_unsupported_or_invalid_semantics(tmp_path, mutation):
    _, processor = _checkpoint_config(tmp_path)
    processor.update(mutation)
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
        tmp_path, tmp_path / "model.bundle", "cvt", "image_to_class_scores", "fp32"
    )
    with pytest.raises((ValueError, NotImplementedError)):
        build(replace(request, **changes), None)
