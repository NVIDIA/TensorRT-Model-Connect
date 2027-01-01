# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import pytest
import torch

from families.visualcloze import quantization
from tensorrt_model_connect import BuildRequest


def tiny_transformer():
    from diffusers import FluxTransformer2DModel

    torch.manual_seed(1231)
    return FluxTransformer2DModel(
        in_channels=64,
        out_channels=16,
        num_layers=2,
        num_single_layers=3,
        attention_head_dim=16,
        num_attention_heads=2,
        joint_attention_dim=32,
        pooled_projection_dim=16,
        guidance_embeds=True,
        axes_dims_rope=(4, 6, 6),
    ).eval()


def tiny_inputs():
    generator = torch.Generator().manual_seed(7)
    return {
        "hidden_states": torch.randn(1, 16, 64, generator=generator),
        "encoder_hidden_states": torch.randn(1, 5, 32, generator=generator),
        "pooled_projections": torch.randn(1, 16, generator=generator),
        "timestep": torch.tensor([0.5]),
        "guidance": torch.tensor([3.5]),
        "img_ids": torch.zeros(16, 3),
        "txt_ids": torch.zeros(5, 3),
        "return_dict": False,
    }


def test_recipe_names_every_projection_once():
    config = tiny_transformer().config
    names = quantization.projection_names(config)
    assert len(names) == len(set(names)) == 2 * 10 + 3 * 5
    assert "transformer_blocks.1.ff.net.2" in names
    assert "single_transformer_blocks.2.proj_out.mlp" in names
    assert not any(name.endswith(("to_out.0", "to_add_out", "norm.linear")) for name in names)


def test_fp8_weight_round_trip_is_within_half_a_step():
    weight = torch.randn(64, 48) * 3
    quantized, scale = quantization.quantize_fp8_weight(weight)
    assert quantized.dtype == torch.float8_e4m3fn and scale.dtype == torch.bfloat16
    assert scale.float() >= weight.abs().max() / 448
    restored = quantized.float() * scale.float()
    # e4m3 keeps 3 mantissa bits: relative error at most 1/16 above the subnormal range.
    large = weight.abs() > 2**-6 * scale.float()
    assert ((restored - weight).abs()[large] <= weight.abs()[large] / 16 + 1e-6).all()
    with pytest.raises(ValueError):
        quantization.quantize_fp8_weight(torch.zeros(4, 4))


def test_split_projection_is_exact():
    linear = torch.nn.Linear(40, 8)
    split = quantization.SplitProjection(linear, 16)
    hidden = torch.randn(2, 3, 40)
    torch.testing.assert_close(split(hidden), linear(hidden), atol=1e-6, rtol=1e-5)


def test_quantized_transformer_tracks_the_bf16_transformer():
    model = tiny_transformer().to(torch.bfloat16)
    inputs = {
        key: value.to(torch.bfloat16) if torch.is_tensor(value) and key != "timestep" else value
        for key, value in tiny_inputs().items()
    }
    with torch.inference_mode():
        expected = model(**inputs)[0].float()
    quantization.split_projections(model)
    maxima = quantization.record_maxima(model, lambda: model(**inputs))
    assert sorted(maxima) == sorted(quantization.projection_names(model.config))
    assert all(value > 0 for value in maxima.values())
    assert quantization.apply(model, maxima) == 35
    assert isinstance(model.single_transformer_blocks[0].proj_out.mlp, quantization.Fp8Linear)
    assert isinstance(model.single_transformer_blocks[0].proj_out.attention, torch.nn.Linear)
    assert isinstance(model.transformer_blocks[0].attn.to_out[0], torch.nn.Linear)
    with torch.inference_mode():
        actual = model(**inputs)[0].float()
    assert torch.isfinite(actual).all()
    relative = (actual - expected).norm() / expected.norm()
    assert relative < 0.1


def test_missing_maxima_are_refused():
    model = tiny_transformer().to(torch.bfloat16)
    quantization.split_projections(model)
    with pytest.raises(ValueError, match="missing"):
        quantization.apply(model, {})


def test_input_scale_multiplier_scales_the_activation_scale():
    linear = torch.nn.Linear(16, 4).to(torch.bfloat16)
    plain = quantization.Fp8Linear(linear, 448.0)
    assert plain.input_scale.item() == 1.0
    names = quantization.projection_names(tiny_transformer().config)
    model = tiny_transformer().to(torch.bfloat16)
    quantization.split_projections(model)
    quantization.apply(model, dict.fromkeys(names, 448.0), input_scale_multiplier=0.25)
    assert model.transformer_blocks[0].attn.to_q.input_scale.item() == 0.25


def test_calibration_cases_are_deterministic_generated_tasks():
    import numpy as np

    first, second = quantization.calibration_cases(), quantization.calibration_cases()
    assert len(first) == 8 and len({case["task_prompt"] for case in first}) == 8
    for one, two in zip(first, second):
        row, query = one["image"]
        assert query[1] is None and query[0].size == row[0].size == row[1].size == (384, 384)
        assert np.array_equal(np.asarray(one["image"][0][1]), np.asarray(two["image"][0][1]))


def test_onnx_lowering_covers_the_custom_ops():
    table = quantization.onnx_translations()
    assert set(table) == {
        torch.ops.visualcloze.fp8_quantize_dequantize.default,
        torch.ops.visualcloze.fp8_dequantize.default,
    }


def test_fp8_requires_bf16_before_loading(tmp_path):
    from families.visualcloze.model import build

    request = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "model.bundle",
        family="visualcloze",
        task="images_text_to_image_edit",
        precision="fp32",
        quantization="fp8",
    )
    with pytest.raises(NotImplementedError, match="bf16"):
        build(request, None)
    with pytest.raises(NotImplementedError):
        build(replace(request, precision="bf16", quantization="nvfp4"), None)
