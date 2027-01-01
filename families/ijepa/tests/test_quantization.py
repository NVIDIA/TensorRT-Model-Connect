# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization: weight scales, build-time calibration, recipe, refusals, engine."""

from __future__ import annotations

from pathlib import Path

import ml_dtypes
import numpy as np
import pytest

from families.ijepa import quantization
from families.ijepa.checkpoint import read_metadata, weight_shapes
from families.ijepa.tests.test_config import _tiny_config, _write_checkpoint
from tools.variant_coverage import covers_variant


def _random_weights(cfg: dict, seed: int, scale: float) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {
        name: (
            1.0 + 0.1 * rng.standard_normal(shape)
            if name.endswith(("layernorm.weight", "before.weight", "after.weight"))
            else scale * rng.standard_normal(shape)
        ).astype(np.float32)
        for name, shape in weight_shapes(cfg).items()
    }


def _tiny(tmp_path: Path, **overrides):
    _write_checkpoint(tmp_path, cfg_override=overrides or None, write_weights=False)
    cfg = read_metadata(tmp_path)
    return cfg, _random_weights(cfg, 7, 0.2)


def test_weight_scale_is_amax_over_448_and_round_trips():
    weight = np.linspace(-3.0, 2.0, 64, dtype=np.float32).reshape(8, 8)
    packed, scale = quantization.quantize_fp8_weight(weight)
    assert scale == pytest.approx(3.0 / 448.0)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    # e4m3 keeps 3 mantissa bits: relative error at most 2**-4 of each value.
    assert np.all(np.abs(restored - weight) <= np.abs(weight) * 2**-4 + 1e-6)


def test_zero_weight_has_no_scale():
    with pytest.raises(ValueError, match="amax"):
        quantization.quantize_fp8_weight(np.zeros((4, 4), np.float32))


def test_calibration_pixels_are_deterministic_normalized_8bit_images(tmp_path):
    cfg, _ = _tiny(tmp_path)
    first = quantization.calibration_pixels(cfg)
    second = quantization.calibration_pixels(cfg)
    np.testing.assert_array_equal(first, second)
    assert first.shape == (32, 3, cfg["input_image_h"], cfg["input_image_w"])
    assert first.dtype == np.float32
    # mean 0.5, std 0.5: 8-bit pixels map to [-1, 1] on a 2/255 grid, each image spans it.
    assert first.min() == pytest.approx(-1.0) and first.max() == pytest.approx(1.0)
    levels = (first + 1.0) * 255.0 / 2.0
    np.testing.assert_allclose(levels, np.round(levels), atol=1e-3)
    assert all(
        image.min() == pytest.approx(-1.0) and image.max() == pytest.approx(1.0) for image in first
    )


def test_calibration_matches_transformers_forward_hooks(tmp_path):
    import torch
    from transformers import IJepaConfig, IJepaModel

    cfg, weights = _tiny(tmp_path)
    raw = _tiny_config()
    model = IJepaModel(
        IJepaConfig(
            hidden_size=raw["hidden_size"],
            num_hidden_layers=raw["num_hidden_layers"],
            num_attention_heads=raw["num_attention_heads"],
            intermediate_size=raw["intermediate_size"],
            image_size=raw["image_size"],
            patch_size=raw["patch_size"],
            layer_norm_eps=raw["layer_norm_eps"],
            qkv_bias=True,
            hidden_dropout_prob=0.0,
            attention_probs_dropout_prob=0.0,
        )
    ).eval()
    missing, unexpected = model.load_state_dict(
        {name: torch.from_numpy(value) for name, value in weights.items()}, strict=False
    )
    assert not missing and not unexpected
    pixels = quantization.calibration_pixels(cfg, count=4)
    expected = dict.fromkeys(quantization.module_names(cfg["num_hidden_layers"]), 0.0)
    modules = dict(model.named_modules())

    def hook(name):
        def record(_, inputs):
            expected[name] = max(expected[name], float(inputs[0].abs().max()))

        return record

    handles = [modules[name].register_forward_pre_hook(hook(name)) for name in expected]
    with torch.inference_mode():
        for image in pixels:
            model(pixel_values=torch.from_numpy(image[None]))
    for handle in handles:
        handle.remove()
    actual = quantization.calibrate_input_amax(cfg, weights, pixels)
    assert actual.keys() == expected.keys()
    for name, value in expected.items():
        assert actual[name] == pytest.approx(value, rel=1e-4), name


def test_every_projection_gets_fp8_weight_and_input_scale(tmp_path):
    cfg, weights = _tiny(tmp_path)
    context, amax = quantization.build_quant_context(cfg, weights, "fp8")
    layers = cfg["num_hidden_layers"]
    assert set(context.projections) == set(quantization.module_names(layers)) == set(amax)
    assert len(context.projections) == len(quantization.PROJECTIONS) * layers
    layer = "encoder.layer.1"
    item = context.projections[f"{layer}.intermediate.dense"]
    matrix = weights[f"{layer}.intermediate.dense.weight"]
    assert item.packed.shape == matrix.T.shape
    assert item.weight_scale == pytest.approx(np.abs(matrix).max() / 448.0)
    assert item.input_scale == pytest.approx(amax[f"{layer}.intermediate.dense"] / 448.0)
    assert not context.should_quantize("layernorm")
    halved, _ = quantization.build_quant_context(cfg, weights, "fp8", input_scale_multiplier=0.5)
    assert halved.projections[f"{layer}.intermediate.dense"].input_scale == pytest.approx(
        item.input_scale / 2
    )


def test_refusals(tmp_path):
    cfg, weights = _tiny(tmp_path)
    with pytest.raises(NotImplementedError, match="fp8"):
        quantization.build_quant_context(cfg, weights, "nvfp4")
    with pytest.raises(ValueError, match="already quantized"):
        quantization.build_quant_context(
            cfg, weights | {"x.weight_scale": weights["layernorm.bias"]}, "fp8"
        )


@pytest.mark.parametrize(
    ("precision", "quantization_name", "message"),
    [("fp32", "fp8", "requires --precision fp16"), ("fp16", "nvfp4", "none or fp8")],
)
def test_build_refuses_unsupported_quantization(tmp_path, precision, quantization_name, message):
    from families.ijepa.model import build
    from tensorrt_model_connect.build import BuildRequest

    _write_checkpoint(tmp_path, write_weights=False)
    request = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "output.bundle",
        family="ijepa",
        task="image_to_token_and_pooled_features",
        precision=precision,
        quantization=quantization_name,
    )
    with pytest.raises(ValueError, match=message):
        build(request, None)


def _run_plan(plan: bytes, pixels: np.ndarray, cfg: dict) -> np.ndarray:
    import tensorrt as trt
    import torch

    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    x = torch.from_numpy(np.ascontiguousarray(pixels[None])).cuda()
    y = torch.empty((cfg["num_patches"], cfg["hidden_size"]), dtype=torch.float32, device="cuda")
    context.set_tensor_address("pixel_values", x.data_ptr())
    context.set_tensor_address("last_hidden_state", y.data_ptr())
    stream = torch.cuda.current_stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    return y.cpu().numpy()


@pytest.mark.gpu
@pytest.mark.trt
@covers_variant(precision="fp16", quantization="fp8")
def test_fp8_plan_runs_close_to_fp16_plan(tmp_path):
    import tensorrt as trt
    import torch

    from families.ijepa.model import build_engine

    assert torch.cuda.is_available(), "TensorRT graph test requires CUDA"
    cfg, _ = _tiny(tmp_path, hidden_size=64, intermediate_size=256)
    weights = _random_weights(cfg, 3, 0.1)
    context, _ = quantization.build_quant_context(cfg, weights, "fp8")
    half = build_engine(weights, cfg, precision="fp16")
    fp8 = build_engine(weights, cfg, precision="fp16", quant_ctx=context)
    inspector = (
        trt.Runtime(trt.Logger(trt.Logger.WARNING))
        .deserialize_cuda_engine(fp8)
        .create_engine_inspector()
    )
    assert "FP8" in inspector.get_engine_information(trt.LayerInformationFormat.JSON).upper()
    pixels = quantization.calibration_pixels(cfg, count=40)[-1]
    actual, expected = _run_plan(fp8, pixels, cfg), _run_plan(half, pixels, cfg)
    assert np.isfinite(actual).all()
    cosine = (actual * expected).sum(-1) / (
        np.linalg.norm(actual, axis=-1) * np.linalg.norm(expected, axis=-1)
    )
    assert cosine.min() > 0.98
    with pytest.raises(ValueError, match="requires fp16"):
        build_engine(weights, cfg, precision="fp32", quant_ctx=context)
