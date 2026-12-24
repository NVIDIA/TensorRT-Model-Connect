# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of Conditional DETR: weight quantization, scale table, build options."""

import json
from pathlib import Path
from types import SimpleNamespace

import ml_dtypes
import numpy as np
import pytest

from families.conditional_detr import calibrate_fp8_scales, model, quantization
from families.conditional_detr.checkpoint import read_config
from families.conditional_detr.weights import tensor_shapes

from .test_precision import _HEIGHT, _WIDTH, _Writer, _random_checkpoint, _request, _run


def _config(encoder_layers=6, decoder_layers=6):
    return SimpleNamespace(encoder_layers=encoder_layers, decoder_layers=decoder_layers)


def _weights(config, rng):
    shapes = tensor_shapes(config)
    return {name: rng.standard_normal(shape).astype(np.float32) for name, shape in shapes.items()}


def _table(config, value=0.02):
    return {name: value for name in quantization.projection_names(config)}


def test_weight_quantization_round_trips_within_e4m3_precision():
    weight = np.random.default_rng(0).standard_normal((8, 32)).astype(np.float32)
    quantized = quantization.quantize_fp8_weight(weight)
    assert quantized.packed.shape == (32, 8) and quantized.packed.dtype == np.uint8
    assert quantized.weight_scale == pytest.approx(np.abs(weight).max() / 448)
    restored = quantized.packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32)
    restored *= quantized.weight_scale
    # e4m3 keeps 3 mantissa bits: relative error at most 2**-4 above the subnormal range.
    np.testing.assert_allclose(restored, weight.T, rtol=2**-4, atol=quantized.weight_scale)
    with pytest.raises(ValueError, match="amax"):
        quantization.quantize_fp8_weight(np.zeros((4, 4), np.float32))


def test_recipe_is_the_feed_forward_linears_of_every_encoder_layer():
    names = quantization.projection_names(_config(2, 3))
    assert names == [
        f"model.encoder.layers.{index}.{name}" for index in range(2) for name in ("fc1", "fc2")
    ]
    with pytest.raises(ValueError, match="unknown"):
        quantization.part_modules(_config(), "heads")


def test_committed_scales_cover_the_recipe():
    path = Path(quantization.__file__).parent / quantization.ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text())
    assert table, "no calibrated checkpoint"
    for key, scales in table.items():
        assert key.startswith("conditional_detr-")
        assert sorted(scales) == sorted(quantization.projection_names(_config()))
        assert all(value is None or 2**-14 <= value < 1 for value in scales.values())


def test_quant_context_refuses_wrong_requests(tmp_path):
    _random_checkpoint(tmp_path)
    config = read_config(tmp_path)
    weights = _weights(config, np.random.default_rng(0))
    table = _table(config)
    with pytest.raises(ValueError, match="fp16"):
        quantization.quant_context(config, weights, "fp8", precision="fp32", scales=table)
    with pytest.raises(NotImplementedError, match="nvfp4"):
        quantization.quant_context(config, weights, "nvfp4", precision="fp16", scales=table)
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        quantization.quant_context(config, weights, "fp8", precision="fp16")
    quantized = {**weights, "model.encoder.layers.0.fc1.weight_scale": np.ones(1, np.float32)}
    with pytest.raises(ValueError, match="already quantized"):
        quantization.quant_context(config, quantized, "fp8", precision="fp16", scales=table)
    missing = dict(table)
    missing.pop(quantization.projection_names(config)[0])
    with pytest.raises(ValueError, match="no activation scale"):
        quantization.quant_context(config, weights, "fp8", precision="fp16", scales=missing)
    extra = {**table, "model.encoder.layers.9.fc1": 0.02}
    with pytest.raises(ValueError, match="does not have"):
        quantization.quant_context(config, weights, "fp8", precision="fp16", scales=extra)


def test_null_scale_keeps_the_projection_unquantized(tmp_path):
    _random_checkpoint(tmp_path)
    config = read_config(tmp_path)
    weights = _weights(config, np.random.default_rng(0))
    table = _table(config)
    first = quantization.projection_names(config)[0]
    table[first] = None
    context = quantization.quant_context(config, weights, "fp8", precision="fp16", scales=table)
    assert not context.should_quantize(first)
    assert all(context.should_quantize(name) for name in table if name != first)


def test_build_refuses_fp8_in_fp32():
    request = SimpleNamespace(
        task="image_to_boxes", backend="trt", precision="fp32", quantization="fp8"
    )
    with pytest.raises(ValueError, match="fp16"):
        model.build(request, None)


def test_calibration_tool_splits_rows_and_marks_outliers():
    assert not calibrate_fp8_scales.is_calibration_row(0)
    assert calibrate_fp8_scales.is_calibration_row(1)
    assert not calibrate_fp8_scales.is_calibration_row(calibrate_fp8_scales.EVAL_STRIDE)
    assert calibrate_fp8_scales.kind_of("model.encoder.layers.3.fc1") == "model.encoder.layers.fc1"
    amax = {f"model.encoder.layers.{index}.fc1": 4.48 for index in range(5)}
    amax["model.encoder.layers.5.fc1"] = 4.48 * 25
    amax["model.decoder.layers.0.fc1"] = 0.0
    table = calibrate_fp8_scales.mark_outliers(amax)
    assert table["model.encoder.layers.0.fc1"] == pytest.approx(0.01)
    assert table["model.encoder.layers.5.fc1"] is None
    assert table["model.decoder.layers.0.fc1"] is None


@pytest.mark.gpu
def test_fp8_engine_runs_fp8_gemms_and_tracks_fp16(tmp_path, monkeypatch):
    import tensorrt as trt

    pytest.importorskip("torch")
    _random_checkpoint(tmp_path)
    config = read_config(tmp_path)
    monkeypatch.setattr(
        quantization, "load_activation_scales", lambda *_: _table(config, value=0.05)
    )
    pixels = np.random.default_rng(1).standard_normal((1, 3, _HEIGHT, _WIDTH)).astype(np.float32)
    plans, outputs = {}, {}
    for name, quantize in (("fp16", None), ("fp8", "fp8")):
        writer = _Writer()
        model.build(
            SimpleNamespace(**{**vars(_request(tmp_path, "fp16")), "quantization": quantize}),
            writer,
        )
        plans[name] = writer.files["engine.plan"]
        outputs[name] = _run(plans[name], pixels)
    engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(plans["fp8"])
    layers = json.loads(
        engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON)
    )["Layers"]
    assert any("FP8" in json.dumps(layer) or "Float8" in json.dumps(layer) for layer in layers)
    for name in ("logits", "pred_boxes"):
        assert np.isfinite(outputs["fp8"][name]).all()
    np.testing.assert_allclose(
        outputs["fp8"]["pred_boxes"], outputs["fp16"]["pred_boxes"], atol=0.1
    )
