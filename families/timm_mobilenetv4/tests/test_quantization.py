# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the timm_mobilenetv4 FP8 self-quantization."""

from __future__ import annotations

import json
import re
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest

pytest.importorskip("tensorrt", reason="TensorRT is required for family builder tests")

try:
    import tensorrt as trt

    from families.timm_mobilenetv4 import calibrate_fp8_scales as calib
    from families.timm_mobilenetv4 import quantization as q
    from families.timm_mobilenetv4.config import ModelConfig
    from families.timm_mobilenetv4.model import (
        _BN_EPS,
        _TimmMobilenetv4Model,
        build as build_family,
    )
    from families.timm_mobilenetv4.tests.test_model import _write_tiny_mnv4
    from tensorrt_model_connect import BuildRequest
except (ImportError, ModuleNotFoundError):
    pytest.skip("tensorrt_model_connect requires TensorRT", allow_module_level=True)


def _tiny(tmp_path: Path, precision: str = "fp16"):
    _write_tiny_mnv4(tmp_path)
    config = ModelConfig.from_dir(tmp_path)
    weights = _TimmMobilenetv4Model().load_weights(str(tmp_path), config, precision=precision)
    cfg = config.raw["_timm_mobilenetv4_config"]
    return config, weights, cfg


def _ctx(config, weights, cfg, scales, monkeypatch, **kwargs):
    monkeypatch.setattr(q, "load_activation_scales", lambda key: scales)
    return q.calibrate_timm_mobilenetv4(
        config.architecture,
        (cfg["image_size_h"], cfg["image_size_w"]),
        cfg["blocks"],
        weights,
        kwargs.pop("quantization", "fp8"),
        precision=kwargs.pop("precision", "fp16"),
        eps=_BN_EPS,
    )


def test_weight_scale_is_amax_over_448_per_output_channel():
    rng = np.random.default_rng(0)
    weight = rng.normal(size=(6, 5, 1, 1)).astype(np.float32)
    weight[2] *= 100.0
    packed, scales = q.quantize_fp8_weight_per_channel(weight)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    np.testing.assert_allclose(scales, np.abs(weight).reshape(6, -1).max(1) / 448.0, rtol=1e-6)
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scales[:, None, None, None]
    # e4m3 keeps 3 mantissa bits: relative error at most 2**-4 of each channel's range.
    error = np.abs(restored - weight).reshape(6, -1).max(1)
    assert np.all(error <= np.abs(weight).reshape(6, -1).max(1) * 2.0**-4)
    # The channel maximum maps exactly to 448.
    assert np.all(
        np.abs(packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32)).reshape(6, -1).max(1) == 448
    )


def test_zero_channel_gets_unit_scale_and_zero_weight_is_rejected():
    weight = np.ones((3, 4, 1, 1), np.float32)
    weight[1] = 0.0
    packed, scales = q.quantize_fp8_weight_per_channel(weight)
    assert scales[1] == 1.0 and not packed[1].any()
    with pytest.raises(ValueError, match="all zero"):
        q.quantize_fp8_weight_per_channel(np.zeros((2, 2, 1, 1), np.float32))
    weight[0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        q.quantize_fp8_weight_per_channel(weight)


def test_folded_batch_norm_matches_convolution_then_norm():
    rng = np.random.default_rng(1)
    weight = rng.normal(size=(4, 3, 1, 1)).astype(np.float32)
    gamma, beta, mean = (rng.normal(size=4).astype(np.float32) for _ in range(3))
    var = rng.uniform(0.5, 2.0, size=4).astype(np.float32)
    x = rng.normal(size=(3, 7)).astype(np.float32)  # [C_in, pixels]
    reference = weight[:, :, 0, 0] @ x
    reference = (reference - mean[:, None]) / np.sqrt(var[:, None] + 1e-5) * gamma[:, None] + beta[
        :, None
    ]
    folded, bias = q.fold_batch_norm(weight, gamma, beta, mean, var, 1e-5)
    np.testing.assert_allclose(
        folded[:, :, 0, 0] @ x + bias[:, None], reference, rtol=1e-5, atol=1e-5
    )


def test_pointwise_convolutions_are_the_1x1_convolutions_inside_the_blocks(tmp_path):
    _, weights, cfg = _tiny(tmp_path)
    names = q.pointwise_convolutions(cfg["blocks"], weights)
    assert names == [
        "blocks.0.1.conv",
        "blocks.1.0.conv_pwl",
        "blocks.2.0.pw_exp.conv",
        "blocks.2.0.pw_proj.conv",
        "blocks.2.1.pw_exp.conv",
        "blocks.2.1.pw_proj.conv",
        "blocks.3.0.pw_exp.conv",
        "blocks.3.0.pw_proj.conv",
        "blocks.4.0.conv",
    ]
    # Every name is paired with the norm that the unquantized build applies after it.
    for name in names:
        assert f"{q._norm_prefix(name)}.running_var" in weights
    assert q._norm_prefix("blocks.1.0.conv_exp") == "blocks.1.0.bn1"
    with pytest.raises(ValueError, match="not a quantizable"):
        q._norm_prefix("conv_head")


def test_scale_key_names_the_model_config_and_the_weights(tmp_path):
    config, weights, cfg = _tiny(tmp_path)
    key = q.scale_key(config.architecture, (224, 224), cfg["blocks"], weights)
    assert re.fullmatch(r"mobilenetv4_conv_small-s224x224-b7-w[0-9.e+]+-[0-9.e+]+", key), key
    weights["conv_stem.weight"] = weights["conv_stem.weight"] * 2
    assert q.scale_key(config.architecture, (224, 224), cfg["blocks"], weights) != key


def test_committed_scales_cover_mobilenetv4_conv_large():
    table = json.loads((Path(q.__file__).parent / q.ACTIVATION_SCALES_FILENAME).read_text())
    large = [key for key in table if key.startswith("mobilenetv4_conv_large-s256x256-b")]
    assert len(large) == 1
    entry = table[large[0]]
    assert len(entry) == 54
    pattern = re.compile(r"^blocks\.\d+\.\d+\.(?:conv|conv_pwl|pw_exp\.conv|pw_proj\.conv)$")
    for name, value in entry.items():
        assert pattern.match(name), name
        assert value is None or (np.isfinite(value) and value > 0)


def test_unknown_model_config_names_the_calibration_tool(tmp_path):
    config, weights, cfg = _tiny(tmp_path)
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales.py"):
        q.calibrate_timm_mobilenetv4(
            config.architecture,
            (224, 224),
            cfg["blocks"],
            weights,
            "fp8",
            precision="fp16",
            eps=_BN_EPS,
        )


def test_context_quantizes_every_pointwise_convolution(tmp_path, monkeypatch):
    config, weights, cfg = _tiny(tmp_path)
    names = q.pointwise_convolutions(cfg["blocks"], weights)
    ctx = _ctx(config, weights, cfg, {name: 0.01 for name in names}, monkeypatch)
    assert sorted(ctx.convolutions) == sorted(names)
    assert not ctx.should_quantize("blocks.2.0.dw_mid.conv")
    assert not ctx.should_quantize("conv_stem")
    conv = ctx.convolutions["blocks.2.0.pw_exp.conv"]
    assert conv.packed.shape == weights["blocks.2.0.pw_exp.conv.weight"].shape
    assert conv.weight_scales.shape == (conv.packed.shape[0],) and conv.input_scale == 0.01


def test_null_scale_leaves_a_convolution_unquantized(tmp_path, monkeypatch):
    config, weights, cfg = _tiny(tmp_path)
    names = q.pointwise_convolutions(cfg["blocks"], weights)
    scales = {name: 0.01 for name in names}
    scales[names[0]] = None
    ctx = _ctx(config, weights, cfg, scales, monkeypatch)
    assert not ctx.should_quantize(names[0]) and ctx.should_quantize(names[1])


def test_missing_or_unexpected_scales_are_errors(tmp_path, monkeypatch):
    config, weights, cfg = _tiny(tmp_path)
    names = q.pointwise_convolutions(cfg["blocks"], weights)
    with pytest.raises(ValueError, match="has no activation scale"):
        _ctx(config, weights, cfg, {name: 0.01 for name in names[1:]}, monkeypatch)
    extra = {name: 0.01 for name in names}
    extra["blocks.2.0.dw_mid.conv"] = 0.01
    with pytest.raises(ValueError, match="not quantized"):
        _ctx(config, weights, cfg, extra, monkeypatch)
    bad = {name: 0.01 for name in names}
    bad[names[0]] = -1.0
    with pytest.raises(ValueError, match="finite and positive"):
        _ctx(config, weights, cfg, bad, monkeypatch)


def test_wrong_mode_precision_or_quantized_checkpoint_is_refused(tmp_path, monkeypatch):
    config, weights, cfg = _tiny(tmp_path)
    scales = {name: 0.01 for name in q.pointwise_convolutions(cfg["blocks"], weights)}
    with pytest.raises(NotImplementedError, match="supports quantization"):
        _ctx(config, weights, cfg, scales, monkeypatch, quantization="nvfp4")
    with pytest.raises(ValueError, match="precision fp16"):
        _ctx(config, weights, cfg, scales, monkeypatch, precision="fp32")
    weights["blocks.1.0.conv_pwl.weight_scale"] = np.ones(1, np.float32)
    with pytest.raises(ValueError, match="already quantized"):
        _ctx(config, weights, cfg, scales, monkeypatch)


def test_build_refuses_other_quantization_modes(tmp_path):
    _write_tiny_mnv4(tmp_path)
    for mode in ("nvfp4", "int8"):
        with pytest.raises(NotImplementedError, match="supports quantization fp8 or none"):
            build_family(
                BuildRequest(
                    model_dir=tmp_path,
                    output_path=tmp_path / "out.bundle",
                    family="timm_mobilenetv4",
                    task="image_to_class_scores",
                    precision="fp16",
                    quantization=mode,
                ),
                writer=None,
            )


def test_outlier_scales_are_stored_as_null():
    scales = {f"blocks.2.{i}.pw_exp.conv": 0.01 for i in range(9)}
    scales["blocks.3.0.pw_proj.conv"] = 0.5
    table, excluded = calib.split_outlier_scales(scales)
    assert excluded == ["blocks.3.0.pw_proj.conv"]
    assert table["blocks.3.0.pw_proj.conv"] is None and table["blocks.2.0.pw_exp.conv"] == 0.01


def test_calibration_images_are_read_in_order(tmp_path):
    from PIL import Image

    for index in range(3):
        Image.new("RGB", (8, 8), (index, 0, 0)).save(tmp_path / f"img_{index:04d}.jpg")
        (tmp_path / f"img_{index:04d}.cls").write_text(str(10 + index))
    pictures, labels = calib.load_images(tmp_path, 1, 5)
    assert labels == [11, 12] and len(pictures) == 2


def _engine_outputs(plan: bytes, pixels: np.ndarray):
    import torch

    engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    inputs = torch.from_numpy(pixels).cuda()
    logits = torch.empty((1, 5), device="cuda")
    context.set_tensor_address("pixel_values", inputs.data_ptr())
    context.set_tensor_address("logits", logits.data_ptr())
    context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    inspector = engine.create_engine_inspector()
    layers = json.loads(inspector.get_engine_information(trt.LayerInformationFormat.JSON))["Layers"]
    return logits.cpu().numpy(), layers


def test_tiny_fp8_engine_runs_fp8_convolutions(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    config, weights, cfg = _tiny(tmp_path)
    # Small weights keep the random tiny network in a sane range.
    for key in list(weights):
        if key.endswith(".weight") and np.ndim(weights[key]) == 4:
            weights[key] = (weights[key] * 0.2).astype(weights[key].dtype)
    names = q.pointwise_convolutions(cfg["blocks"], weights)
    ctx = _ctx(config, weights, cfg, {name: 4.0 / 448.0 for name in names}, monkeypatch)
    model = _TimmMobilenetv4Model()
    fp8_plan = model.build_engine(config, weights, precision="fp16", quant_ctx=ctx)
    fp16_plan = model.build_engine(config, weights, precision="fp16")
    pixels = np.random.default_rng(0).normal(size=(1, 3, 224, 224)).astype(np.float32)
    fp8_logits, fp8_layers = _engine_outputs(fp8_plan, pixels)
    fp16_logits, _ = _engine_outputs(fp16_plan, pixels)
    assert np.all(np.isfinite(fp8_logits))
    cosine = float(
        (fp8_logits * fp16_logits).sum()
        / (np.linalg.norm(fp8_logits) * np.linalg.norm(fp16_logits))
    )
    assert cosine > 0.95, cosine
    fp8_inputs = [
        layer for layer in fp8_layers if "fp8" in json.dumps(layer.get("Inputs", [])).lower()
    ]
    assert len(fp8_inputs) >= len(names)
    with pytest.raises(ValueError, match="precision fp16"):
        model.build_engine(config, weights, precision="fp32", quant_ctx=ctx)
