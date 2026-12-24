# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 recipe, weight quantization and activation-scale table of the DDPM UNet."""

from dataclasses import replace
import json
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest

from families.ddpm import calibrate_fp8_scales, quantization
from families.ddpm.model import build
from tensorrt_model_connect import BuildRequest

CIFAR10_CONFIG = {
    "block_out_channels": [128, 256, 256, 256],
    "layers_per_block": 2,
    "sample_size": 32,
}


def _cifar10_conv_names():
    """Convolution module names of the published CIFAR-10 UNet."""
    names = ["conv_in", "conv_out"]
    for level in range(4):
        for layer in range(2):
            names += [f"down_blocks.{level}.resnets.{layer}.{conv}" for conv in ("conv1", "conv2")]
        if level < 3:
            names.append(f"down_blocks.{level}.downsamplers.0.conv")
            names.append(f"up_blocks.{level}.upsamplers.0.conv")
        for layer in range(3):
            names += [
                f"up_blocks.{level}.resnets.{layer}.{conv}"
                for conv in ("conv1", "conv2", "conv_shortcut")
            ]
    names += [
        f"mid_block.resnets.{layer}.{conv}" for layer in range(2) for conv in ("conv1", "conv2")
    ]
    names.append("down_blocks.1.resnets.0.conv_shortcut")
    return names


def _weights(names):
    rng = np.random.default_rng(0)
    weights = {
        f"{name}.weight": rng.standard_normal((4, 4, 3, 3)).astype(np.float32) for name in names
    }
    weights["time_embedding.linear_1.weight"] = np.ones((8, 4), np.float32)
    weights["conv_in.bias"] = np.zeros(4, np.float32)
    return weights


def test_recipe_quantizes_first_resnet_and_resampling_convolutions():
    names = quantization.quantized_names(_weights(_cifar10_conv_names()))
    assert names and all(name.endswith(("conv1", "samplers.0.conv")) for name in names)
    assert "down_blocks.0.downsamplers.0.conv" in names
    assert "up_blocks.2.upsamplers.0.conv" in names
    for excluded in (
        "conv_in",
        "conv_out",
        "mid_block.resnets.0.conv2",
        "up_blocks.0.resnets.0.conv_shortcut",
        "time_embedding.linear_1",
    ):
        assert excluded not in names
    assert not quantization.is_quantized("down_blocks.0.resnets.0.conv1", 2)


def test_weight_quantization_round_trip():
    weight = np.random.default_rng(1).standard_normal((8, 4, 3, 3)).astype(np.float32)
    packed, scale = quantization.quantize_fp8_weight(weight)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    assert scale == pytest.approx(np.abs(weight).max() / 448)
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    # e4m3 keeps 3 mantissa bits: relative step 1/8 at most, half of it after rounding.
    assert np.all(np.abs(restored - weight) <= np.abs(weight) / 16 + scale * 2**-9)
    with pytest.raises(ValueError):
        quantization.quantize_fp8_weight(np.zeros((2, 2, 1, 1), np.float32))


def test_committed_scales_cover_the_cifar10_unet():
    key = quantization.scale_key(CIFAR10_CONFIG)
    assert key == "ddpm-c128-256-256-256-l2-s32"
    scales = quantization.load_activation_scales(key)
    expected = quantization.quantized_names(_weights(_cifar10_conv_names()))
    assert sorted(scales) == expected
    assert all(np.isfinite(value) and value > 0 for value in scales.values())
    context = quantization.quant_context(_weights(_cifar10_conv_names()), CIFAR10_CONFIG)
    assert set(context.scales) == set(expected)


def test_scale_table_mismatches_are_refused():
    weights = _weights(_cifar10_conv_names())
    with pytest.raises(NotImplementedError, match="no calibrated FP8"):
        quantization.quant_context(weights, {**CIFAR10_CONFIG, "sample_size": 64})
    weights["down_blocks.0.resnets.9.conv1.weight"] = np.ones((4, 4, 3, 3), np.float32)
    with pytest.raises(ValueError, match="no activation scale"):
        quantization.quant_context(weights, CIFAR10_CONFIG)
    fewer = {
        key: value
        for key, value in _weights(_cifar10_conv_names()).items()
        if not key.startswith("mid_block.resnets.1.conv1")
    }
    with pytest.raises(ValueError, match="not quantized"):
        quantization.quant_context(fewer, CIFAR10_CONFIG)


def test_fp8_requires_the_fp16_engine(tmp_path):
    request = BuildRequest(
        tmp_path, tmp_path / "out.bundle", "ddpm", "image_generation", "fp32", quantization="fp8"
    )
    with pytest.raises(NotImplementedError, match="precision fp16"):
        build(request, None)
    with pytest.raises(NotImplementedError, match="quantization"):
        build(replace(request, precision="fp16", quantization="nvfp4"), None)


def test_calibration_cli_defaults_to_the_committed_table(tmp_path):
    args = calibrate_fp8_scales.parse_args(["--model-dir", str(tmp_path)])
    assert args.seeds == 64 and args.steps == 100
    assert (
        args.output == Path(quantization.__file__).parent / quantization.ACTIVATION_SCALES_FILENAME
    )
    assert json.loads(args.output.read_text())
