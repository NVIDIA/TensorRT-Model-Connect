# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint identity and ALIGN encoder topology tests."""

import pytest

from tensorrt_model_connect.model_support import ModelMetadata

from families.align.config import blocks, validate_preprocessor
from families.align.support import describe


def test_only_standalone_align_is_claimed():
    support = describe(ModelMetadata(config={"model_type": "align"}, model_index={}))
    assert support is not None
    assert support.tasks == ("text_image_to_relevance",)
    assert support.default_precision == "fp32"
    assert describe(ModelMetadata(config={"model_type": "efficientnet"}, model_index={})) is None


def test_stride_resets_and_odd_padding_follows_reference_block_index():
    config = dict(
        in_channels=[32, 16],
        out_channels=[16, 24],
        kernel_sizes=[3, 5],
        num_block_repeats=[1, 1],
        depth_coefficient=1.1,
        width_coefficient=2,
        depth_divisor=8,
        strides=[1, 2],
        expand_ratios=[1, 6],
        depthwise_padding=[2],
    )
    first, repeat, downsample, last = blocks(config)
    assert (first.inputs, first.outputs, first.residual) == (64, 32, False)
    assert (repeat.inputs, repeat.outputs, repeat.residual) == (32, 32, True)
    assert (downsample.stride, downsample.pre_padding, downsample.post_padding) == (2, 2, 2)
    assert (last.stride, last.pre_padding, last.post_padding, last.residual) == (1, 2, 2, True)
    config["depthwise_padding"] = []
    assert blocks(config)[2].pre_padding == 1


def test_preprocessor_rejects_a_different_scaling_contract():
    config = {
        "do_resize": True,
        "do_center_crop": True,
        "do_rescale": True,
        "do_normalize": False,
        "include_top": False,
        "rescale_offset": True,
        "rescale_factor": 2 / 255,
        "resample": 2,
        "size": {"height": 346, "width": 346},
        "crop_size": {"height": 289, "width": 289},
    }
    validate_preprocessor(config, 289)
    config["rescale_offset"] = False
    with pytest.raises(ValueError, match="rescale_offset"):
        validate_preprocessor(config, 289)
