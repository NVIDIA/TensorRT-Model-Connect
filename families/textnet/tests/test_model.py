# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import json

import numpy as np
import pytest

from families.textnet.model import build, folded_batch_norm, fused_block, resolve
from tensorrt_model_connect import BuildRequest


def _config(root):
    cfg = {
        "model_type": "textnet",
        "architectures": ["TextNetBackbone"],
        "stem_act_func": "relu",
        "stem_num_channels": 3,
        "stem_out_channels": 64,
        "stem_kernel_size": 3,
        "stem_stride": 2,
        "depths": [2, 2, 1, 1],
        "hidden_sizes": [64, 64, 128, 256, 512],
        "conv_layer_kernel_sizes": [[[3, 3], [3, 1]], [[1, 3], [3, 3]], [[3, 3]], [[3, 3]]],
        "conv_layer_strides": [[1, 2], [2, 1], [2], [2]],
        "batch_norm_eps": 1e-5,
        "out_indices": [1, 2, 3, 4],
        "out_features": ["stage1", "stage2", "stage3", "stage4"],
    }
    processor = {
        "size": {"shortest_edge": 640},
        "size_divisor": 32,
        "image_mean": [0.485, 0.456, 0.406],
        "image_std": [0.229, 0.224, 0.225],
    }
    (root / "config.json").write_text(json.dumps(cfg))
    (root / "preprocessor_config.json").write_text(json.dumps(processor))
    return cfg, processor


def test_output_order_channels_and_strides_match_backbone(tmp_path):
    _config(tmp_path)
    _, runtime = resolve(tmp_path)
    assert runtime["shortest_edge"] == 640
    assert runtime["max_image_side"] == 1280
    assert [(v["channels"], v["stride"]) for v in runtime["outputs"]] == [
        (64, 4),
        (128, 8),
        (256, 16),
        (512, 32),
    ]


def test_batchnorm_folding_matches_independent_equation():
    weights = {
        "bn.weight": np.array([2, -3], np.float32),
        "bn.bias": np.array([1, 4], np.float32),
        "bn.running_mean": np.array([5, 6], np.float32),
        "bn.running_var": np.array([4, 9], np.float32),
    }
    source = np.array([[2, 9], [7, 1]], np.float32)
    scale, bias = folded_batch_norm(weights, "bn", 1e-5)
    expected = (source - weights["bn.running_mean"]) / np.sqrt(
        weights["bn.running_var"] + 1e-5
    ) * weights["bn.weight"] + weights["bn.bias"]
    np.testing.assert_allclose(source * scale + bias, expected, atol=1e-6)


@pytest.mark.parametrize(
    "changes",
    [
        {"stem_act_func": "gelu"},
        {"batch_norm_eps": 0},
        {"depths": [1, 2, 1, 1]},
        {"out_indices": [4, 1]},
    ],
)
def test_changed_topology_is_rejected(tmp_path, changes):
    cfg, _ = _config(tmp_path)
    cfg.update(changes)
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    with pytest.raises((ValueError, NotImplementedError)):
        resolve(tmp_path)


@pytest.mark.parametrize(
    "changes",
    [{"resample": 3}, {"do_center_crop": True}, {"size_divisor": 16}, {"image_std": [0, 1, 1]}],
)
def test_changed_processor_is_rejected(tmp_path, changes):
    _, processor = _config(tmp_path)
    processor.update(changes)
    (tmp_path / "preprocessor_config.json").write_text(json.dumps(processor))
    with pytest.raises((ValueError, NotImplementedError)):
        resolve(tmp_path)


@pytest.mark.parametrize(
    "changes",
    [
        {"precision": "bf16"},
        {"backend": "trt_rtx"},
        {"task": "image_to_class_scores"},
        {"max_batch_size": 2},
        {"quantization": "fp8"},
        {"image_height": 224},
        {"dynamic_kv_cache": True},
        {"max_sequence_length": 32},
    ],
)
def test_unsupported_requests_fail_before_loading_checkpoint(tmp_path, changes):
    request = BuildRequest(
        tmp_path, tmp_path / "model.bundle", "textnet", "image_to_spatial_features", "fp32"
    )
    with pytest.raises((ValueError, NotImplementedError)):
        build(replace(request, **changes), None)


def _conv(source, weight, bias, stride):
    """Direct NCHW cross-correlation with "same" padding for odd kernels (batch 1)."""
    height, width = weight.shape[2:]
    padded = np.pad(source, ((0, 0), ((height - 1) // 2,) * 2, ((width - 1) // 2,) * 2))
    rows = (source.shape[1] - 1) // stride + 1
    cols = (source.shape[2] - 1) // stride + 1
    out = np.zeros((weight.shape[0], rows, cols))
    for y in range(rows):
        for x in range(cols):
            patch = padded[:, y * stride : y * stride + height, x * stride : x * stride + width]
            out[:, y, x] = np.tensordot(weight, patch, axes=3)
    return out + bias[:, None, None]


def _batch_norm(rng, weights, name, channels):
    weights[name + ".weight"] = rng.uniform(0.5, 1.5, channels).astype(np.float32)
    weights[name + ".bias"] = rng.normal(size=channels).astype(np.float32)
    weights[name + ".running_mean"] = rng.normal(size=channels).astype(np.float32)
    weights[name + ".running_var"] = rng.uniform(0.5, 2, channels).astype(np.float32)


@pytest.mark.parametrize(
    ("kernel", "stride", "in_channels", "out_channels"),
    [([3, 3], 1, 4, 4), ([3, 1], 1, 4, 4), ([1, 3], 1, 4, 4), ([3, 3], 2, 4, 6), ([3, 1], 1, 3, 5)],
)
def test_fused_block_equals_sum_of_branches(kernel, stride, in_channels, out_channels):
    rng = np.random.default_rng(3)
    weights = {}
    branches = [("main_conv", "main_batch_norm", tuple(kernel))]
    if kernel[1] != 1:
        branches.append(("vertical_conv", "vertical_batch_norm", (kernel[0], 1)))
    if kernel[0] != 1:
        branches.append(("horizontal_conv", "horizontal_batch_norm", (1, kernel[1])))
    for convolution, normalization, shape in branches:
        weights[f"b.{convolution}.weight"] = rng.normal(
            size=(out_channels, in_channels, *shape)
        ).astype(np.float32)
        _batch_norm(rng, weights, f"b.{normalization}", out_channels)
    identity = stride == 1 and in_channels == out_channels
    if identity:
        _batch_norm(rng, weights, "b.rbr_identity", out_channels)
    source = rng.normal(size=(in_channels, 7, 6))
    expected = 0
    for convolution, normalization, _ in branches:
        scale, bias = folded_batch_norm(weights, f"b.{normalization}", 1e-5)
        weight = weights[f"b.{convolution}.weight"] * scale[:, None, None, None]
        expected = expected + _conv(source, weight, bias, stride)
    if identity:
        scale, bias = folded_batch_norm(weights, "b.rbr_identity", 1e-5)
        expected = expected + source * scale[:, None, None] + bias[:, None, None]
    weight, bias = fused_block(weights, "b", kernel, stride, in_channels, 1e-5)
    assert weight.shape == (out_channels, in_channels, *kernel)
    np.testing.assert_allclose(_conv(source, weight, bias, stride), expected, atol=1e-4)
