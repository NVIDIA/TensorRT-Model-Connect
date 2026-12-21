# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The ALIGN base checkpoint geometry and fixed RGB preprocessing contract."""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Block:
    inputs: int
    outputs: int
    expanded: int
    squeeze: int
    kernel: int
    stride: int
    pre_padding: int
    post_padding: int
    residual: bool


def _width(config, channels):
    scaled = channels * config["width_coefficient"]
    divisor = config["depth_divisor"]
    rounded = max(divisor, int(scaled + divisor / 2) // divisor * divisor)
    return rounded + divisor if rounded < 0.9 * scaled else rounded


def blocks(config):
    """Expand stages into residual blocks with the checkpoint's explicit padding."""

    result = []
    stages = zip(
        config["in_channels"],
        config["out_channels"],
        config["kernel_sizes"],
        config["num_block_repeats"],
        config["strides"],
        config["expand_ratios"],
        strict=True,
    )
    for channels_in, channels_out, kernel, repeats, first_stride, expansion in stages:
        if kernel not in {3, 5} or first_stride not in {1, 2} or expansion < 1:
            raise ValueError("Unsupported ALIGN vision block")
        outputs = _width(config, channels_out)
        for repeat in range(math.ceil(repeats * config["depth_coefficient"])):
            stride = 1 if repeat else first_stride
            inputs = outputs if repeat else _width(config, channels_in)
            asymmetric = stride == 2 and len(result) not in config["depthwise_padding"]
            result.append(
                Block(
                    inputs,
                    outputs,
                    inputs * expansion,
                    max(1, int(inputs * config.get("squeeze_expansion_ratio", 0.25))),
                    kernel,
                    stride,
                    kernel // 2 - int(asymmetric),
                    kernel // 2,
                    repeat > 0,
                )
            )
    return result


def validate_preprocessor(config, image_size):
    expected = {
        "do_resize": True,
        "do_center_crop": True,
        "do_rescale": True,
        "do_normalize": False,
        "include_top": False,
        "rescale_offset": True,
        "rescale_factor": 2 / 255,
        "resample": 2,
        "size": {"height": 346, "width": 346},
        "crop_size": {"height": image_size, "width": image_size},
    }
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f"Unsupported ALIGN preprocessor setting {key}")
