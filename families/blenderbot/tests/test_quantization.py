# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Blenderbot FP8: weight format, projection coverage, scale table, calibration tool, engine."""

from dataclasses import replace
import json
import math
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest
from families.blenderbot import calibrate_fp8_scales, model, quantization
from families.blenderbot.quantization import (
    ACTIVATION_SCALES_FILENAME,
    FP8_E4M3_MAX,
    make_quant_context,
    projections,
    quantize_fp8_weight,
    scale_key,
)

_CONFIG = {"d_model": 8, "encoder_layers": 2, "encoder_ffn_dim": 16}
_STEMS = ("q_proj", "k_proj", "v_proj", "out_proj")


def _weights(config=_CONFIG):
    """One small weight per encoder projection of the checkpoint."""
    names = [
        f"model.encoder.layers.{layer}.{stem}"
        for layer in range(config["encoder_layers"])
        for stem in [f"self_attn.{name}" for name in _STEMS] + ["fc1", "fc2"]
    ]
    return {f"{name}.weight": np.ones((2, 2), np.float32) for name in names}


@pytest.fixture
def scales(monkeypatch):
    table = {name: 0.01 for name in projections(_CONFIG)}
    monkeypatch.setattr(quantization, "load_activation_scales", lambda _config: table)
    return table


def test_fp8_weight_scale_and_round_trip():
    weight = np.random.default_rng(0).normal(size=(16, 32)).astype(np.float32)
    packed, scale = quantize_fp8_weight(weight)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    assert scale == pytest.approx(np.abs(weight).max() / FP8_E4M3_MAX)
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    assert np.abs(restored - weight).max() <= np.abs(weight).max() / 16
    packed, scale = quantize_fp8_weight(np.zeros((2, 2), np.float32))
    assert scale == quantization.WEIGHT_SCALE_FLOOR and not packed.any()


def test_fp8_build_quantizes_query_key_value_and_mlp(scales):
    ctx = make_quant_context(_weights(), _CONFIG)
    assert len(ctx.input_scales) == 10
    assert ctx.should_quantize("model.encoder.layers.1.fc2")
    assert not ctx.should_quantize("model.encoder.layers.0.self_attn.out_proj")


def test_null_entry_and_table_mismatch(scales):
    scales["model.encoder.layers.1.fc2"] = None
    assert not make_quant_context(_weights(), _CONFIG).should_quantize("model.encoder.layers.1.fc2")
    del scales["model.encoder.layers.0.fc1"]
    with pytest.raises(ValueError, match="calibrate_fp8_scales.py"):
        make_quant_context(_weights(), _CONFIG)


def test_invalid_scale_and_quantized_checkpoint_are_rejected(scales):
    scales["model.encoder.layers.0.fc1"] = math.inf
    with pytest.raises(ValueError, match="finite and positive"):
        make_quant_context(_weights(), _CONFIG)
    scales["model.encoder.layers.0.fc1"] = 0.01
    weights = {**_weights(), "model.encoder.layers.0.fc1.weight_scale": np.ones(1, np.float32)}
    with pytest.raises(ValueError, match="already quantized"):
        make_quant_context(weights, _CONFIG)


def test_unknown_model_config_names_the_calibration_tool():
    other = {**_CONFIG, "d_model": 16}
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales.py"):
        make_quant_context(_weights(other), other)


def test_committed_table_covers_the_released_checkpoint():
    table = json.loads(
        (Path(quantization.__file__).parent / ACTIVATION_SCALES_FILENAME).read_text()
    )
    config = {"d_model": 1280, "encoder_layers": 2, "encoder_ffn_dim": 5120}
    entries = table[scale_key(config)]
    assert set(entries) == set(projections(config))
    assert all(
        value is not None and math.isfinite(value) and value > 0 for value in entries.values()
    )


def test_quantized_build_needs_an_fp16_engine(tmp_path):
    request = BuildRequest(
        tmp_path,
        tmp_path / "out.bundle",
        "blenderbot",
        "text_to_token_features",
        "fp32",
        quantization="fp8",
    )
    with pytest.raises(NotImplementedError, match="fp16"):
        model.build(request, None)
    with pytest.raises(NotImplementedError, match="fp8 or none"):
        model.build(replace(request, precision="fp16", quantization="nvfp4"), None)


def test_calibration_names_outliers_and_paragraphs():
    name = calibrate_fp8_scales.projection_name
    assert (
        name("model.encoder.layers.1.self_attn.v_proj") == "model.encoder.layers.1.self_attn.v_proj"
    )
    assert name("model.encoder.layers.1.fc2") == "model.encoder.layers.1.fc2"
    assert name("model.encoder.layers.1.self_attn.out_proj") is None
    assert name("model.decoder.layers.1.fc2") is None
    table = {f"model.encoder.layers.{layer}.fc2": 1.0 for layer in range(5)}
    table["model.encoder.layers.4.fc2"] = 25.0
    marked = calibrate_fp8_scales.mark_outliers(table)
    assert marked["model.encoder.layers.4.fc2"] is None
    assert marked["model.encoder.layers.0.fc2"] == 1.0
    texts = ["= Heading =", "short"] + [f"{index} " + "x" * 300 for index in range(5)]
    assert [text.split()[0] for text in calibrate_fp8_scales.paragraphs(texts, 3)] == [
        "0",
        "2",
        "4",
    ]
    with pytest.raises(ValueError, match="fewer"):
        calibrate_fp8_scales.paragraphs(texts, 6)


def test_calibration_cli(monkeypatch):
    calls = []
    monkeypatch.setattr(calibrate_fp8_scales, "calibrate", lambda *args: calls.append(args))
    monkeypatch.setattr(
        "sys.argv", ["calibrate_fp8_scales", "calibrate", "--model-dir", "/m", "--samples", "8"]
    )
    calibrate_fp8_scales.main()
    assert calls == [(Path("/m"), 8, 64)]


def test_tiny_fp8_encoder_matches_reference():
    """A small FP8 encoder (scales from the reference's own activations) stays close."""
    from families.blenderbot.tests.test_model import run_tiny_encoder

    def context(amax):
        names = [name for name in amax if calibrate_fp8_scales.projection_name(name)]
        assert len(names) == 10
        return quantization.BlenderbotQuantContext(
            {name: amax[name] / FP8_E4M3_MAX for name in names}
        )

    features, expected = run_tiny_encoder("fp16", context, scales_from_reference=True)
    assert np.isfinite(features.numpy()).all()
    error = float((features - expected).abs().max()) / float(expected.abs().max())
    assert error < 0.1, error
