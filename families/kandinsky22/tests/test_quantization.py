# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 recipe, weight quantization and activation-scale table of the Kandinsky 2.2 UNet."""

from dataclasses import replace
import json
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest

from families.kandinsky22 import calibrate_fp8_scales, quantization
from families.kandinsky22.model import build
from tensorrt_model_connect import BuildRequest

# UNet model config of kandinsky-community/kandinsky-2-2-decoder.
DECODER_CONFIG = {
    "act_fn": "silu",
    "addition_embed_type": "image",
    "addition_embed_type_num_heads": 64,
    "attention_head_dim": 64,
    "block_out_channels": [384, 768, 1152, 1536],
    "cross_attention_dim": 768,
    "down_block_types": [
        "ResnetDownsampleBlock2D",
        "SimpleCrossAttnDownBlock2D",
        "SimpleCrossAttnDownBlock2D",
        "SimpleCrossAttnDownBlock2D",
    ],
    "encoder_hid_dim": 1280,
    "encoder_hid_dim_type": "image_proj",
    "in_channels": 4,
    "layers_per_block": 3,
    "mid_block_type": "UNetMidBlock2DSimpleCrossAttn",
    "norm_num_groups": 32,
    "out_channels": 8,
    "resnet_time_scale_shift": "scale_shift",
    "sample_size": 64,
    "up_block_types": [
        "SimpleCrossAttnUpBlock2D",
        "SimpleCrossAttnUpBlock2D",
        "SimpleCrossAttnUpBlock2D",
        "ResnetUpsampleBlock2D",
    ],
}


def _meta_unet(config):
    import torch
    from diffusers import UNet2DConditionModel

    with torch.device("meta"):
        return UNet2DConditionModel(**config)


def _conv_names(model):
    import torch

    return sorted(
        name for name, module in model.named_modules() if isinstance(module, torch.nn.Conv2d)
    )


def test_recipe_quantizes_the_first_resnet_convolutions():
    import torch

    model = _meta_unet(DECODER_CONFIG)
    convs = _conv_names(model)
    names = [name for name in convs if quantization.is_quantized(name)]
    assert len(names) == 36 and all(name.endswith(".conv1") for name in names)
    assert sum(".downsamplers." in name or ".upsamplers." in name for name in names) == 6
    assert {"conv_in", "conv_out"} <= set(convs) - set(names)
    assert not any(quantization.is_quantized(name) for name in convs if name.endswith("conv2"))
    linear = [name for name, module in model.named_modules() if isinstance(module, torch.nn.Linear)]
    assert linear and not any(quantization.is_quantized(name) for name in linear)


def test_committed_scales_cover_the_decoder_unet():
    key = quantization.scale_key(DECODER_CONFIG)
    assert key == "kandinsky22-c384-768-1152-1536-l3-s64"
    scales = quantization.load_activation_scales(key)
    model = _meta_unet(DECODER_CONFIG)
    assert sorted(scales) == [
        name for name in _conv_names(model) if quantization.is_quantized(name)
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
    assert quantization.module_name("/model/down_blocks.0/resnets.1/conv1/Conv") == (
        "down_blocks.0.resnets.1.conv1"
    )
    assert quantization.module_name("/model/conv_in/Conv") == "conv_in"
    assert quantization.module_name("/Conv") == ""
    assert quantization.module_name("onnx::Conv_12") == ""


def test_scale_table_mismatches_are_refused():
    with pytest.raises(NotImplementedError, match="no calibrated FP8"):
        quantization.load_activation_scales("kandinsky22-c32-l1-s8")
    weights = {"a.conv1": (np.ones((1, 1, 3, 3)), np.zeros(1))}
    with pytest.raises(ValueError, match="different convolutions"):
        quantization.QuantContext(weights, {"b.conv1": 0.1})


def test_fp8_requires_the_fp16_engine(tmp_path):
    request = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "model.bundle",
        family="kandinsky22",
        task="embedding_to_image",
        precision="fp32",
        quantization="fp8",
    )
    with pytest.raises(NotImplementedError, match="precision fp16"):
        build(request, None)
    with pytest.raises(NotImplementedError):
        build(replace(request, precision="fp16", quantization="nvfp4"), None)


def test_calibration_prompts_and_cli_defaults(tmp_path):
    rows = ["Prompt\tCategory"] + [f"prompt number {index:03d}\tx" for index in range(300)]
    tsv = tmp_path / "prompts.tsv"
    tsv.write_text("\n".join(rows + ["short\tx", "prompt number 000\tx"]) + "\n")
    prompts = calibrate_fp8_scales.select_prompts(tsv, 128)
    assert len(prompts) == 128 == len(set(prompts))
    assert prompts == calibrate_fp8_scales.parti_prompts(tsv)[:128]
    assert "short" not in calibrate_fp8_scales.parti_prompts(tsv)
    with pytest.raises(ValueError):
        calibrate_fp8_scales.select_prompts(tsv, 257)
    args = calibrate_fp8_scales.parse_args(
        ["--model-dir", str(tmp_path), "--prior-dir", str(tmp_path)]
    )
    assert (args.prompts, args.steps) == (128, 50)
    assert (
        args.output == Path(quantization.__file__).parent / quantization.ACTIVATION_SCALES_FILENAME
    )
    assert json.loads(args.output.read_text())
