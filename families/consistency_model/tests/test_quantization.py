# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 recipe, weight quantization and activation-scale table of the consistency-model UNet."""

from dataclasses import replace
import json
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest

from families.consistency_model import calibrate_fp8_scales, quantization
from families.consistency_model.model import build
from tensorrt_model_connect import BuildRequest

# UNet model config of openai/diffusers-cd_imagenet64_l2.
IMAGENET64_CONFIG = {
    "act_fn": "silu",
    "attention_head_dim": 64,
    "attn_norm_num_groups": 32,
    "block_out_channels": [192, 384, 576, 768],
    "down_block_types": [
        "ResnetDownsampleBlock2D",
        "AttnDownBlock2D",
        "AttnDownBlock2D",
        "AttnDownBlock2D",
    ],
    "downsample_padding": 1,
    "downsample_type": "resnet",
    "flip_sin_to_cos": True,
    "freq_shift": 0,
    "in_channels": 3,
    "layers_per_block": 3,
    "norm_eps": 1e-05,
    "norm_num_groups": 32,
    "num_class_embeds": 1000,
    "out_channels": 3,
    "resnet_time_scale_shift": "scale_shift",
    "sample_size": 64,
    "time_embedding_type": "positional",
    "up_block_types": ["AttnUpBlock2D", "AttnUpBlock2D", "AttnUpBlock2D", "ResnetUpsampleBlock2D"],
    "upsample_type": "resnet",
}


def _meta_unet(config):
    import torch
    from diffusers import UNet2DModel

    with torch.device("meta"):
        return UNet2DModel(**config)


def _conv_names(model):
    import torch

    return sorted(
        name for name, module in model.named_modules() if isinstance(module, torch.nn.Conv2d)
    )


def test_recipe_quantizes_the_resnet_convolutions():
    import torch

    model = _meta_unet(IMAGENET64_CONFIG)
    convs = _conv_names(model)
    names = [name for name in convs if quantization.is_quantized(name, 4)]
    assert len(names) == 72 and all(name.endswith((".conv1", ".conv2")) for name in names)
    assert {"conv_in", "conv_out"} <= set(convs) - set(names)
    assert all(
        name.endswith("conv_shortcut") for name in set(convs) - set(names) - {"conv_in", "conv_out"}
    )
    assert not quantization.is_quantized("time_embedding.linear_1", 2)
    linear = [name for name, module in model.named_modules() if isinstance(module, torch.nn.Linear)]
    assert linear and not any(quantization.is_quantized(name, 2) for name in linear)


def test_committed_scales_cover_the_imagenet64_unet():
    key = quantization.scale_key(IMAGENET64_CONFIG)
    assert key == "consistency-c192-384-576-768-l3-s64"
    scales = quantization.load_activation_scales(key)
    model = _meta_unet(IMAGENET64_CONFIG)
    assert sorted(scales) == [
        name for name in _conv_names(model) if quantization.is_quantized(name, 4)
    ]
    assert all(np.isfinite(value) and value > 0 for value in scales.values())


def test_weight_quantization_round_trip():
    weight = np.random.default_rng(1).standard_normal((8, 4, 3, 3)).astype(np.float32)
    packed, scale = quantization.quantize_fp8_weight(weight)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    assert scale == pytest.approx(np.abs(weight).max() / 448)
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    assert np.all(np.abs(restored - weight) <= np.abs(weight) / 16 + scale * 2**-9)
    with pytest.raises(ValueError):
        quantization.quantize_fp8_weight(np.zeros((2, 2, 1, 1), np.float32))


def test_onnx_node_names_map_to_modules():
    assert quantization.module_name("/model/down_blocks.0/resnets.1/conv2/Conv") == (
        "down_blocks.0.resnets.1.conv2"
    )
    assert quantization.module_name("/model/conv_in/Conv") == "conv_in"
    assert quantization.module_name("/Conv") == ""
    assert quantization.module_name("onnx::Conv_12") == ""


def test_scale_table_mismatches_are_refused():
    with pytest.raises(NotImplementedError, match="no calibrated FP8"):
        quantization.load_activation_scales("consistency-c32-l1-s8")
    weights = {"a.conv1": (np.ones((1, 1, 3, 3)), np.zeros(1))}
    with pytest.raises(ValueError, match="different convolutions"):
        quantization.QuantContext(weights, {"b.conv1": 0.1})


def test_fp8_requires_the_fp16_engine(tmp_path):
    request = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "model.bundle",
        family="consistency_model",
        task="class_id_to_image",
        precision="fp32",
        quantization="fp8",
    )
    with pytest.raises(NotImplementedError, match="precision fp16"):
        build(request, None)
    with pytest.raises(NotImplementedError):
        build(replace(request, precision="fp16", quantization="nvfp4"), None)


def test_calibration_cli_defaults_to_the_committed_table(tmp_path):
    args = calibrate_fp8_scales.parse_args(["--model-dir", str(tmp_path)])
    assert args.samples == 512
    assert (
        args.output == Path(quantization.__file__).parent / quantization.ACTIVATION_SCALES_FILENAME
    )
    assert json.loads(args.output.read_text())
