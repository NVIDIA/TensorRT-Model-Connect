# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

import numpy as np

from families.pp_ocrv5_server_det.weights import (
    NECK_SCALE,
    expected_shapes,
    rescale_neck,
    validate_weight_shapes,
)


def test_server_backbone_and_progressive_head_shapes():
    shapes = expected_shapes()
    assert shapes["model.backbone.embedder.stem1.convolution.weight"] == (32, 3, 3, 3)
    assert shapes["model.backbone.encoder.stages.2.blocks.2.layers.5.conv2.convolution.weight"] == (
        192,
        1,
        5,
        5,
    )
    assert shapes["head.local_refinement_module.convolution_backbone.convolution.weight"] == (
        64,
        65,
        3,
        3,
    )
    assert shapes["head.binarize_head.conv_final.weight"] == (64, 1, 2, 2)


def test_rejects_wrong_progressive_head_shape():
    shapes = expected_shapes()
    shapes["head.binarize_head.conv_final.weight"] = (1, 64, 2, 2)
    with pytest.raises(ValueError, match="head.binarize_head.conv_final.weight"):
        validate_weight_shapes(shapes)


def test_neck_rescale_is_undone_by_the_first_head_norm():
    rng = np.random.default_rng(0)
    weights = {
        key: rng.standard_normal(shape).astype(np.float32)
        for key, shape in expected_shapes().items()
    }
    norm = "head.binarize_head.conv_down.norm."
    weights[norm + "running_var"] = np.abs(weights[norm + "running_var"]) + 0.1
    scaled = rescale_neck(weights)
    block = "model.neck.intraclass_blocks.1."
    changed = {
        "model.neck.input_channel_adjustment_convolution.2.weight": NECK_SCALE,
        block + "conv_reduce_channel.bias": NECK_SCALE,
        block + "symmetric_conv_long_midratio.bias": NECK_SCALE,
        block + "conv_final.convolution.bias": NECK_SCALE,
        block + "conv_final.norm.bias": NECK_SCALE,
        block + "conv_final.norm.running_mean": NECK_SCALE,
        norm + "weight": 1 / NECK_SCALE,
        norm + "running_mean": NECK_SCALE,
    }
    for key, factor in changed.items():
        np.testing.assert_array_equal(scaled[key], weights[key] * factor)
    for key in (
        "model.neck.input_feature_projection_convolution.0.weight",
        block + "conv_final.norm.weight",
        block + "conv_final.norm.running_var",
        norm + "bias",
        norm + "running_var",
        "head.binarize_head.conv_up.convolution.bias",
    ):
        assert scaled[key] is weights[key]
    # The first head norm sees the scaled input x * s; its output stays unchanged.
    x = rng.standard_normal(64).astype(np.float32)

    def folded(values, source):
        scale = values[norm + "weight"] / np.sqrt(values[norm + "running_var"] + 1e-5)
        return scale * source + values[norm + "bias"] - values[norm + "running_mean"] * scale

    np.testing.assert_allclose(folded(scaled, x * NECK_SCALE), folded(weights, x), rtol=1e-6)
