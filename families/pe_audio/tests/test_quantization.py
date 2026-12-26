# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""PE-Audio FP8: weight scaling, scale table coverage, calibration tool, tiny engine."""

import json
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest
from tensorrt_model_connect import BuildRequest

from families.pe_audio import calibrate_fp8_scales, quantization
from families.pe_audio.model import build
from tools.variant_coverage import covers_variant
from families.pe_audio.quantization import (
    ACTIVATION_SCALES_FILENAME,
    LAYER_PROJECTIONS,
    WEIGHT_SCALE_FLOOR,
    projections,
    quantize,
    quantize_fp8_weight,
    scale_key,
)

# The published pe-a-frame-large audio config.
LARGE = dict(hidden_size=1792, num_hidden_layers=28, intermediate_size=4800)


def test_weight_scale_is_amax_over_448():
    weight = np.random.default_rng(1).normal(0.0, 0.1, (16, 32)).astype(np.float32)
    packed, scale = quantize_fp8_weight(weight)
    assert scale == pytest.approx(float(np.abs(weight).max()) / 448.0)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    assert np.abs(restored - weight).max() <= 0.07 * np.abs(weight).max()


def test_weight_scale_has_a_floor():
    for weight in (np.zeros((4, 4), np.float32), np.full((4, 4), 1e-30, np.float32)):
        packed, scale = quantize_fp8_weight(weight)
        assert scale == WEIGHT_SCALE_FLOOR
        assert np.isfinite(packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32)).all()
    with pytest.raises(ValueError, match="non-finite"):
        quantize_fp8_weight(np.array([[np.inf]], np.float32))


def test_scale_table_covers_the_published_config():
    path = Path(quantization.__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text())
    assert list(table) == [scale_key(LARGE)]
    scales = table[scale_key(LARGE)]
    assert sorted(scales) == sorted(projections(LARGE))
    assert len(scales) == 28 * len(LAYER_PROJECTIONS)
    assert all(value is None or 2.0**-14 <= value < 1 for value in scales.values())


def test_unknown_config_is_an_error():
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        quantization.load_activation_scales(dict(LARGE, num_hidden_layers=12))


def _tiny(monkeypatch, scales):
    config = dict(hidden_size=32, num_hidden_layers=2, intermediate_size=48)
    monkeypatch.setattr(quantization, "load_activation_scales", lambda _config: scales)
    generator = np.random.default_rng(0)
    weights = {}
    for name in projections(config):
        weights[name + ".weight"] = generator.normal(0, 0.05, (32, 32)).astype(np.float32)
    return config, weights


def test_quantize_every_projection_and_skip_outliers(monkeypatch):
    names = projections(dict(num_hidden_layers=2))
    scales = {name: 0.01 for name in names}
    scales[names[3]] = None
    config, weights = _tiny(monkeypatch, scales)
    context = quantize(weights, config)
    assert sorted(context.projections) == sorted(set(names) - {names[3]})
    entry = context.projections[names[0]]
    assert entry.input_scale == 0.01 and entry.packed.shape == (32, 32)


def test_quantize_rejects_mismatched_tables_and_quantized_checkpoints(monkeypatch):
    names = projections(dict(num_hidden_layers=2))
    config, weights = _tiny(monkeypatch, {name: 0.01 for name in names[1:]})
    with pytest.raises(ValueError, match="does not match"):
        quantize(weights, config)
    config, weights = _tiny(monkeypatch, {name: 0.01 for name in names})
    weights[names[0] + ".weight_scale"] = np.float32(1)
    with pytest.raises(ValueError, match="already quantized"):
        quantize(weights, config)
    config, weights = _tiny(monkeypatch, {name: 1e-6 for name in names})
    with pytest.raises(ValueError, match="normal FP16"):
        quantize(weights, config)


def test_fp8_needs_fp16(tmp_path):
    for precision in ("fp32",):
        with pytest.raises(NotImplementedError, match="needs precision fp16"):
            build(
                BuildRequest(
                    tmp_path,
                    tmp_path / "test.bundle",
                    "pe_audio",
                    "audio_features",
                    precision,
                    quantization="fp8",
                ),
                None,
            )
    with pytest.raises(NotImplementedError, match="fp8 or none"):
        build(
            BuildRequest(
                tmp_path,
                tmp_path / "test.bundle",
                "pe_audio",
                "audio_features",
                "fp16",
                quantization="nvfp4",
            ),
            None,
        )


def test_calibration_tool_names_outliers_and_clips():
    assert calibrate_fp8_scales.projection_name("audio_encoder.layers.3.mlp.down_proj") == (
        "audio_encoder.layers.3.mlp.down_proj"
    )
    assert calibrate_fp8_scales.projection_name("audio_encoder.layers.3.mlp") is None
    assert calibrate_fp8_scales.projection_name("text_model.layers.3.mlp.down_proj") is None
    scales = {f"audio_encoder.layers.{i}.mlp.down_proj": 1.0 for i in range(5)}
    scales["audio_encoder.layers.4.mlp.down_proj"] = 30.0
    marked = calibrate_fp8_scales.mark_outliers(scales)
    assert marked["audio_encoder.layers.4.mlp.down_proj"] is None
    assert marked["audio_encoder.layers.0.mlp.down_proj"] == 1.0
    short = calibrate_fp8_scales.clip(np.ones(10, np.float32))
    assert short.shape == (96000,) and short[:10].sum() == 10 and not short[10:].any()
    long = calibrate_fp8_scales.clip(np.arange(100000, dtype=np.float32) / 1e5)
    assert long.shape == (96000,) and long[0] == pytest.approx(0.02)


@pytest.mark.gpu
@covers_variant(precision="fp16", quantization="fp8")
def test_tiny_fp8_engine(monkeypatch):
    """A tiny FP16 + FP8 engine runs FP8 kernels and stays close to the PyTorch model."""
    import tensorrt as trt
    import torch
    from families.pe_audio.tests.math_check import tiny_model
    from families.pe_audio.tests.test_precision import cosine, run_tiny

    config, model, weights = tiny_model()
    amax = {}
    hooks = [
        module.register_forward_pre_hook(
            lambda _m, args, name=name: amax.__setitem__(
                name, max(amax.get(name, 0.0), float(args[0].abs().max()))
            )
        )
        for name, module in model.named_modules()
        if calibrate_fp8_scales.projection_name(name)
    ]
    torch.manual_seed(7)
    with torch.inference_mode():
        model.get_audio_embeds(
            torch.randn(1, 1, 160, device="cuda") * 0.15,
            padding_mask=torch.ones(1, 160, device="cuda", dtype=torch.int64),
        )
    for hook in hooks:
        hook.remove()
    monkeypatch.setattr(
        quantization, "load_activation_scales", lambda _c: {k: v / 448 for k, v in amax.items()}
    )
    quant = quantize(weights, config.audio_config.to_dict())
    assert len(quant.projections) == len(projections(config.audio_config.to_dict()))
    _, fp16, expected = run_tiny("fp16")
    engine, fp8, _ = run_tiny("fp16", quant=quant)
    layers = engine.create_engine_inspector().get_engine_information(
        trt.LayerInformationFormat.JSON
    )
    assert "FP8" in layers.upper()
    assert np.isfinite(fp8).all() and cosine(fp8, expected).min() > 0.99
    assert not np.array_equal(fp8, fp16)
