# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""DiffLlama FP8: weight scaling, projection coverage, calibration tool, tiny engines."""

from __future__ import annotations

import json
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest

from families.diffllama import calibrate_fp8_scales
from families.diffllama import quantization as quantization_module
from families.diffllama.tests.test_precision import tiny_error
from families.diffllama.quantization import (
    ACTIVATION_SCALES_FILENAME,
    LAYER_PROJECTIONS,
    WEIGHT_SCALE_FLOOR,
    make_quant_context,
    projections,
    quantize_fp8_weight,
    scale_key,
)

# The model config of kajuma/DiffLlama-0.3B-handcut that the FP8 path reads.
_CFG = {"hidden_size": 2048, "num_hidden_layers": 16, "intermediate_size": 8192}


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
    weight[0, 0] = np.inf
    with pytest.raises(ValueError, match="amax"):
        quantize_fp8_weight(weight)


def test_every_layer_projection_is_quantized(scales) -> None:
    ctx = make_quant_context(_weights(), _CFG, "fp8")
    assert len(ctx.input_scales) == 16 * len(LAYER_PROJECTIONS) == 112
    assert ctx.has_fp8_weights
    assert ctx.should_quantize("model.layers.0.self_attn.o_proj")
    assert ctx.should_quantize("model.layers.15.mlp.down_proj")
    assert not ctx.should_quantize("model.embed_tokens")
    assert not ctx.should_quantize("lm_head")


def test_outlier_projection_stays_unquantized(scales) -> None:
    scales["model.layers.1.mlp.down_proj"] = None
    ctx = make_quant_context(_weights(), _CFG, "fp8")
    assert not ctx.should_quantize("model.layers.1.mlp.down_proj")
    assert ctx.should_quantize("model.layers.1.mlp.up_proj")


def test_missing_or_unused_entries_are_errors(scales) -> None:
    del scales["model.layers.3.self_attn.k_proj"]
    with pytest.raises(ValueError, match="calibrate_fp8_scales.py"):
        make_quant_context(_weights(), _CFG, "fp8")
    scales["model.layers.3.self_attn.k_proj"] = 0.01
    scales["model.layers.16.mlp.up_proj"] = 0.01
    with pytest.raises(ValueError, match="without a projection"):
        make_quant_context(_weights(), _CFG, "fp8")


@pytest.mark.parametrize("value", [0.0, -1.0, float("nan")])
def test_non_positive_scale_is_an_error(scales, value) -> None:
    scales["model.layers.0.mlp.gate_proj"] = value
    with pytest.raises(ValueError, match="positive"):
        make_quant_context(_weights(), _CFG, "fp8")


def test_already_quantized_checkpoint_and_other_formats_are_rejected(scales) -> None:
    weights = _weights()
    weights["model.layers.0.mlp.down_proj.input_scale"] = np.ones((1,), np.float32)
    with pytest.raises(ValueError, match="already quantized"):
        make_quant_context(weights, _CFG, "fp8")
    with pytest.raises(NotImplementedError, match="nvfp4"):
        make_quant_context(_weights(), _CFG, "nvfp4")


def test_unknown_model_config_names_the_calibration_tool() -> None:
    other = dict(_CFG, num_hidden_layers=2)
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales.py"):
        make_quant_context(_weights(other), other, "fp8")


def test_committed_scales_cover_every_projection() -> None:
    path = Path(quantization_module.__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text())
    assert list(table) == [scale_key(_CFG)] == ["diffllama-h2048-l16-i8192"]
    values = table[scale_key(_CFG)]
    assert sorted(values) == sorted(projections(_CFG))
    finite = [v for v in values.values() if v is not None]
    assert all(np.isfinite(v) and v > 0 for v in finite)
    assert len(finite) >= 0.95 * len(values)


def test_calibration_tool_maps_module_names_to_checkpoint_names() -> None:
    name = calibrate_fp8_scales.projection_name
    for module in projections(_CFG):
        assert name(module) == module
    assert name("model.embed_tokens") is None
    assert name("lm_head") is None
    assert name("model.layers.0.self_attn") is None
    assert name("model.layers.0.self_attn.q_proj.weight") is None


def test_calibration_tool_windows_and_outliers() -> None:
    windows = calibrate_fp8_scales.text_windows(list(range(1000)), 7, 4, length=8)
    assert windows == [[7, *range(i * 248, i * 248 + 7)] for i in range(4)]
    with pytest.raises(ValueError, match="not enough"):
        calibrate_fp8_scales.text_windows(list(range(10)), 7, 4, length=8)
    table = {name: 0.01 for name in projections(_CFG)}
    table["model.layers.1.mlp.down_proj"] = 0.5
    table["model.layers.2.mlp.down_proj"] = 0.15
    marked = calibrate_fp8_scales.mark_outliers(table)
    assert marked["model.layers.1.mlp.down_proj"] is None
    assert marked["model.layers.2.mlp.down_proj"] == 0.15
    assert sum(v is None for v in marked.values()) == 1


def test_calibration_tool_cli(monkeypatch, tmp_path: Path) -> None:
    calls = []
    monkeypatch.setattr(calibrate_fp8_scales, "calibrate", lambda *args: calls.append(args))
    monkeypatch.setattr(
        "sys.argv",
        ["calibrate", "calibrate", "--model-dir", str(tmp_path), "--text", str(tmp_path)],
    )
    calibrate_fp8_scales.main()
    assert calls == [(tmp_path, tmp_path, 512)]


def test_tiny_fp8_engine_follows_the_reference(tmp_path) -> None:
    assert tiny_error(tmp_path, "fp16", quant_scale=0.05) <= 0.15
