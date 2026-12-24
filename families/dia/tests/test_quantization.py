# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dia fp16 and FP8 builds: weight scaling, projection coverage, calibration tool, tiny engines."""

from __future__ import annotations

from dataclasses import replace
import json
import re
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest

from families.dia import calibrate_fp8_scales
from families.dia import quantization as quantization_module
from families.dia.model import build
from families.dia.tests.test_precision import tiny_logits
from families.dia.quantization import (
    ACTIVATION_SCALES_FILENAME,
    DECODER_PROJECTIONS,
    ENCODER_PROJECTIONS,
    WEIGHT_SCALE_FLOOR,
    make_quant_context,
    projections,
    quantize_fp8_weight,
    scale_key,
)

# The model config of nari-labs/Dia-1.6B-0626 that the FP8 path reads.
_CFG = {
    "encoder_config": {"hidden_size": 1024, "num_hidden_layers": 12, "intermediate_size": 4096},
    "decoder_config": {"hidden_size": 2048, "num_hidden_layers": 18, "intermediate_size": 8192},
}


def _weights(cfg: dict = _CFG) -> dict[str, np.ndarray]:
    return {f"{name}.weight": np.ones((4, 4), np.float32) for name in projections(cfg)}


@pytest.fixture
def scales(monkeypatch):
    table = {name: 0.01 for name in projections(_CFG)}
    monkeypatch.setattr(quantization_module, "load_activation_scales", lambda _cfg: table)
    return table


def test_fp8_weight_scale_is_amax_over_448() -> None:
    weight = np.random.default_rng(1).normal(0.0, 0.1, (16, 32)).astype(np.float32)
    packed, scale = quantize_fp8_weight(weight)
    assert scale == pytest.approx(float(np.abs(weight).max()) / 448.0)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    assert np.abs(restored - weight).max() <= 0.07 * np.abs(weight).max()


def test_fp8_weight_scale_has_a_floor_and_rejects_non_finite() -> None:
    packed, scale = quantize_fp8_weight(np.zeros((4, 4), np.float32))
    assert scale == WEIGHT_SCALE_FLOOR
    assert np.isfinite(packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32)).all()
    weight = np.ones((4, 4), np.float32)
    weight[0, 0] = np.nan
    with pytest.raises(ValueError, match="amax"):
        quantize_fp8_weight(weight)


def test_encoder_and_decoder_projections_are_quantized(scales) -> None:
    ctx = make_quant_context(_weights(), _CFG, "fp8")
    assert len(ctx.input_scales) == 12 * len(ENCODER_PROJECTIONS) + 18 * len(DECODER_PROJECTIONS)
    assert ctx.has_fp8_weights
    assert ctx.should_quantize("model.encoder.layers.0.self_attention.q_proj")
    assert ctx.should_quantize("model.decoder.layers.17.cross_attention.v_proj")
    assert ctx.should_quantize("model.decoder.layers.3.mlp.gate_up_proj")
    assert not ctx.should_quantize("logits_dense")
    assert not ctx.should_quantize("model.decoder.embeddings.embed")


def test_outlier_projection_stays_unquantized(scales) -> None:
    scales["model.encoder.layers.11.mlp.down_proj"] = None
    ctx = make_quant_context(_weights(), _CFG, "fp8")
    assert not ctx.should_quantize("model.encoder.layers.11.mlp.down_proj")
    assert ctx.should_quantize("model.encoder.layers.10.mlp.down_proj")


def test_missing_or_unused_entries_are_errors(scales) -> None:
    del scales["model.decoder.layers.0.cross_attention.k_proj"]
    with pytest.raises(ValueError, match="calibrate_fp8_scales.py"):
        make_quant_context(_weights(), _CFG, "fp8")
    scales["model.decoder.layers.0.cross_attention.k_proj"] = 0.01
    scales["model.decoder.layers.18.mlp.down_proj"] = 0.01
    with pytest.raises(ValueError, match="without a projection"):
        make_quant_context(_weights(), _CFG, "fp8")


@pytest.mark.parametrize("value", [0.0, -1.0, float("nan")])
def test_non_positive_scale_is_an_error(scales, value) -> None:
    scales["model.encoder.layers.0.mlp.down_proj"] = value
    with pytest.raises(ValueError, match="positive"):
        make_quant_context(_weights(), _CFG, "fp8")


def test_already_quantized_checkpoint_and_other_formats_are_rejected(scales) -> None:
    weights = _weights()
    weights["model.decoder.layers.0.mlp.down_proj.weight_scale"] = np.ones((1,), np.float32)
    with pytest.raises(ValueError, match="already quantized"):
        make_quant_context(weights, _CFG, "fp8")
    with pytest.raises(NotImplementedError, match="nvfp4"):
        make_quant_context(_weights(), _CFG, "nvfp4")


def test_unknown_model_config_names_the_calibration_tool() -> None:
    other = json.loads(json.dumps(_CFG))
    other["decoder_config"]["num_hidden_layers"] = 2
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales.py"):
        make_quant_context(_weights(other), other, "fp8")


def test_committed_scales_cover_every_projection() -> None:
    path = Path(quantization_module.__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text())
    assert list(table) == [scale_key(_CFG)] == ["dia-e1024x12-i4096-d2048x18-i8192"]
    values = table[scale_key(_CFG)]
    assert sorted(values) == sorted(projections(_CFG))
    finite = [v for v in values.values() if v is not None]
    assert all(np.isfinite(v) and v > 0 for v in finite)
    assert len(finite) >= 0.95 * len(values)


def test_calibration_tool_maps_module_names_to_checkpoint_names() -> None:
    name = calibrate_fp8_scales.projection_name
    for module in projections(_CFG)[:6] + projections(_CFG)[-10:]:
        assert name(module) == module
    assert name("model.decoder.layers.0.cross_attention.o_proj") is not None
    assert name("model.encoder.layers.0.cross_attention.q_proj") is None
    assert name("logits_dense") is None
    assert name("model.decoder.embeddings.embed") is None
    assert name("model.decoder.layers.0.mlp") is None


def test_calibration_tool_marks_outliers_per_stack_and_kind() -> None:
    table = {name: 0.01 for name in projections(_CFG)}
    table["model.encoder.layers.11.mlp.down_proj"] = 0.4
    table["model.decoder.layers.2.mlp.down_proj"] = 0.15
    marked = calibrate_fp8_scales.mark_outliers(table)
    assert marked["model.encoder.layers.11.mlp.down_proj"] is None
    assert marked["model.decoder.layers.2.mlp.down_proj"] == 0.15
    assert sum(v is None for v in marked.values()) == 1


def test_calibration_tool_phrases_fit_the_profile() -> None:
    lines = [
        " = Heading = ",
        " The quick brown fox jumps over the lazy dog near the river bank today . ",
        " Short line . ",
    ] * 8
    result = calibrate_fp8_scales.phrases(lines, 4)
    assert len(result) == 4
    assert all(re.fullmatch(r"\[S1\] [A-Za-z' ,-]+\.( \[S2\] [A-Za-z' ,-]+\.)?", p) for p in result)
    assert "[S2]" in result[3] and all(len(p) < 80 for p in result)


def test_calibration_tool_cli(monkeypatch, tmp_path: Path) -> None:
    calls = []
    monkeypatch.setattr(calibrate_fp8_scales, "calibrate", lambda *args: calls.append(args))
    monkeypatch.setattr(
        "sys.argv",
        ["calibrate", "calibrate", "--model-dir", str(tmp_path), "--text", str(tmp_path)],
    )
    calibrate_fp8_scales.main()
    assert calls == [(tmp_path, tmp_path, 64)]


@pytest.mark.parametrize("quantization", ["nvfp4", "int8"])
def test_build_rejects_other_formats(tmp_path, quantization) -> None:
    request = BuildRequest(tmp_path, tmp_path / "dia.bundle", "dia", "text_to_speech", "fp16")
    with pytest.raises(NotImplementedError, match="fp8 or none"):
        build(replace(request, quantization=quantization), None)


def test_tiny_fp8_engine_follows_fp32() -> None:
    expected = tiny_logits("fp32")
    error = float((tiny_logits("fp16", quant_scale=0.02) - expected).abs().max())
    assert error <= 0.2 * float(expected.abs().max()), error
