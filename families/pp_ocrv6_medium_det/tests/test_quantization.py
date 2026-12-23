# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization: layer list, weight quantizer, committed scales, build request checks."""

import json
from pathlib import Path

import numpy as np
import pytest

from families.pp_ocrv6_medium_det import quantization
from families.pp_ocrv6_medium_det.calibrate_fp8_scales import null_tiny_scales
from families.pp_ocrv6_medium_det.model import build
from families.pp_ocrv6_medium_det.quantization import (
    QuantizedWeights,
    conv_names,
    quantize_fp8,
    quantize_fp8_conv_weight,
    scale_key,
)
from families.pp_ocrv6_medium_det.weights import expected_shapes
from tensorrt_model_connect import BuildRequest


def _weights(seed=0):
    rng = np.random.default_rng(seed)
    return {
        key: rng.standard_normal(shape).astype(np.float32)
        for key, shape in expected_shapes().items()
    }


def _scales(value=0.02):
    return {name: value for name in conv_names()}


def test_conv_names_are_the_dense_convolutions():
    names = conv_names()
    assert len(names) == 90
    assert "model.backbone.encoder.convolution.stem1.convolution" not in names
    assert "model.backbone.encoder.convolution.stem2a.convolution" in names
    assert "head.conv_down.convolution" in names
    assert not any(
        part in name
        for name in names
        for part in ("token_conv", "squeeze_excitation", "head.conv_up", "head.conv_final")
    )
    assert sum(".backbone." in name for name in names) == 30


def test_weight_quantizer_scales_each_output_channel():
    rng = np.random.default_rng(0)
    weight = rng.standard_normal((8, 4, 3, 3)).astype(np.float32)
    weight[3] *= 100.0
    packed, scale = quantize_fp8_conv_weight(weight)
    amax = np.abs(weight).reshape(8, -1).max(axis=1)
    np.testing.assert_allclose(scale, amax / 448.0, rtol=1e-6)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    import ml_dtypes

    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale.reshape(-1, 1, 1, 1)
    assert np.all(np.abs(restored - weight).reshape(8, -1).max(axis=1) <= amax * 0.07)
    weight[1] = 0.0
    assert quantize_fp8_conv_weight(weight)[1][1] == 1.0
    with pytest.raises(ValueError, match="amax"):
        quantize_fp8_conv_weight(np.zeros((2, 2, 1, 1), dtype=np.float32))


def test_committed_scales_cover_every_quantized_convolution():
    path = Path(quantization.__file__).parent / quantization.ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    assert list(table) == [key for key in table if key.startswith("pp-ocrv6-medium-det-w")]
    for scales in table.values():
        assert sorted(scales) == conv_names()
        assert all(
            value is None or value >= quantization.FP16_MIN_NORMAL for value in scales.values()
        )


def test_scale_key_follows_the_weights():
    assert scale_key(_weights(0)) != scale_key(_weights(1))
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        quantize_fp8(_weights(), "fp16")


def test_context_quantizes_every_scaled_convolution(monkeypatch):
    weights = _weights()
    scales = _scales()
    scales["head.conv_down.convolution"] = None
    monkeypatch.setattr(quantization, "load_activation_scales", lambda _: scales)
    context = quantize_fp8(weights, "fp16")
    assert len(context.convolutions) == 89
    assert not context.should_quantize("head.conv_down.convolution")
    name = "model.neck.input_feature_projection_convolution.0"
    packed, scale = quantize_fp8_conv_weight(weights[name + ".weight"])
    assert np.array_equal(context.convolutions[name].packed, packed)
    np.testing.assert_array_equal(context.convolutions[name].weight_scale, scale)
    assert QuantizedWeights({"a": 1}, context).quant is context


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda s: s.pop("head.conv_down.convolution"), "no activation scale"),
        (lambda s: s.update({"head.conv_final": 0.1}), "not quantized"),
        (lambda s: s.update({"head.conv_down.convolution": 0.0}), "finite and positive"),
        (lambda s: s.update({"head.conv_down.convolution": 1e-6}), "smallest normal fp16"),
    ],
)
def test_bad_scale_tables_are_refused(monkeypatch, change, message):
    scales = _scales()
    change(scales)
    monkeypatch.setattr(quantization, "load_activation_scales", lambda _: scales)
    with pytest.raises(ValueError, match=message):
        quantize_fp8(_weights(), "fp16")


def test_fp8_needs_fp16():
    with pytest.raises(ValueError, match="precision fp16"):
        quantize_fp8(_weights(), "fp32")


def test_calibration_leaves_near_zero_inputs_unquantized():
    table, excluded = null_tiny_scales({"a": 0.5, "b": 1e-6})
    assert table == {"a": 0.5, "b": None} and excluded == ["b"]


@pytest.mark.parametrize(
    ("precision", "quantization_name", "message"),
    [("fp32", "fp8", "FP8 needs precision fp16"), ("fp16", "nvfp4", "fp8 or none")],
)
def test_build_refuses_unsupported_quantization(tmp_path, precision, quantization_name, message):
    request = BuildRequest(
        model_dir=tmp_path / "absent",
        output_path=tmp_path / "detector.bundle",
        family="pp_ocrv6_medium_det",
        task="image_to_boxes",
        precision=precision,
        quantization=quantization_name,
    )
    with pytest.raises(ValueError, match=message):
        build(request, None)
