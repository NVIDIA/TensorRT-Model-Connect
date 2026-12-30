# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FP8 self-quantization of the text encoder: weights, scale table, context and calibration tool."""

from __future__ import annotations

import json
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest

from families.sam3_lite_text import calibrate_fp8_scales, quantization

TEXT_CONFIG = {
    "hidden_size": 8,
    "num_hidden_layers": 6,
    "intermediate_size": 16,
    "num_attention_heads": 2,
    "vocab_size": 64,
    "max_position_embeddings": 77,
    "use_repmixer_blocks": True,
}


def _weights(scale: float = 1.0):
    weights = {}
    for layer in quantization.attention_layers(TEXT_CONFIG):
        base = f"text_encoder.layers.{layer}"
        for part in ("q_proj", "k_proj", "v_proj", "out_proj"):
            weights[f"{base}.self_attn.{part}.weight"] = scale * np.linspace(
                -1, 1, 64, dtype=np.float32
            ).reshape(8, 8)
        weights[f"{base}.mlp.fc1.weight"] = scale * np.ones((16, 8), dtype=np.float32)
        weights[f"{base}.mlp.fc2.weight"] = scale * np.ones((8, 16), dtype=np.float32)
    return weights


def _scales(value: float = 0.01):
    return {name: value for name in quantization.projection_names(TEXT_CONFIG)}


def test_attention_layers_skip_the_repmixer_blocks():
    assert quantization.attention_layers(TEXT_CONFIG) == [1, 2, 3, 4]
    dense = dict(TEXT_CONFIG, use_repmixer_blocks=False)
    assert quantization.attention_layers(dense) == [0, 1, 2, 3, 4, 5]
    assert quantization.projection_names(TEXT_CONFIG) == [
        "text_encoder.layers.1.self_attn.qkv",
        "text_encoder.layers.1.self_attn.out_proj",
        "text_encoder.layers.1.mlp.fc1",
        "text_encoder.layers.1.mlp.fc2",
        "text_encoder.layers.2.self_attn.qkv",
        "text_encoder.layers.2.self_attn.out_proj",
        "text_encoder.layers.2.mlp.fc1",
        "text_encoder.layers.2.mlp.fc2",
        "text_encoder.layers.3.self_attn.qkv",
        "text_encoder.layers.3.self_attn.out_proj",
        "text_encoder.layers.3.mlp.fc1",
        "text_encoder.layers.3.mlp.fc2",
        "text_encoder.layers.4.self_attn.qkv",
        "text_encoder.layers.4.self_attn.out_proj",
        "text_encoder.layers.4.mlp.fc1",
        "text_encoder.layers.4.mlp.fc2",
    ]


def test_weight_quantization_uses_one_amax_scale():
    weight = np.array([[0.5, -0.25], [0.125, 0.0]], dtype=np.float32)
    packed, scale = quantization.quantize_fp8_weight(weight)
    assert scale == pytest.approx(0.5 / quantization.FP8_E4M3_MAX)
    assert packed.dtype == np.uint8 and packed.shape == (2, 2)
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    assert restored == pytest.approx(weight, abs=scale * 16)
    assert restored[0, 0] == pytest.approx(0.5)


def test_weight_quantization_refuses_dead_weights():
    with pytest.raises(ValueError, match="amax"):
        quantization.quantize_fp8_weight(np.zeros((2, 2), dtype=np.float32))


def test_scale_key_depends_on_the_checkpoint():
    key = quantization.scale_key(TEXT_CONFIG, _weights())
    assert key.startswith("sam3-litetext-h8-l6-i16-n2-v64-s77-")
    assert key != quantization.scale_key(TEXT_CONFIG, _weights(scale=2.0))
    assert key != quantization.scale_key(dict(TEXT_CONFIG, intermediate_size=32), _weights())


def test_calibrate_quantizes_every_projection(monkeypatch):
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: _scales())
    ctx = quantization.calibrate(TEXT_CONFIG, _weights(), "fp8")
    assert sorted(ctx.scales) == sorted(quantization.projection_names(TEXT_CONFIG))
    qkv = ctx.scales["text_encoder.layers.1.self_attn.qkv"]
    assert len(qkv.weights) == 3 and qkv.input_scale == pytest.approx(0.01)
    assert len(ctx.scales["text_encoder.layers.1.mlp.fc1"].weights) == 1
    assert ctx.should_quantize("text_encoder.layers.1.mlp.fc1")
    assert not ctx.should_quantize("text_encoder.layers.0.mlp.fc1")


def test_calibrate_keeps_a_null_scale_unquantized(monkeypatch):
    table = _scales()
    table["text_encoder.layers.1.mlp.fc2"] = None
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: table)
    ctx = quantization.calibrate(TEXT_CONFIG, _weights(), "fp8")
    assert not ctx.should_quantize("text_encoder.layers.1.mlp.fc2")
    assert ctx.should_quantize("text_encoder.layers.2.mlp.fc2")


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda table: table.pop("text_encoder.layers.1.mlp.fc1"), "no activation scale"),
        (lambda table: table.update({"text_encoder.layers.0.mlp.fc1": 0.1}), "unknown projections"),
        (lambda table: table.update({"text_encoder.layers.1.mlp.fc1": 0.0}), "not positive"),
    ],
)
def test_calibrate_refuses_a_broken_scale_table(monkeypatch, mutate, message):
    table = _scales()
    mutate(table)
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: table)
    with pytest.raises(ValueError, match=message):
        quantization.calibrate(TEXT_CONFIG, _weights(), "fp8")


def test_calibrate_refuses_an_unsupported_scheme(monkeypatch):
    monkeypatch.setattr(quantization, "load_activation_scales", lambda *_: _scales())
    with pytest.raises(NotImplementedError, match="nvfp4"):
        quantization.calibrate(TEXT_CONFIG, _weights(), "nvfp4")


def test_unknown_model_config_names_the_calibration_tool():
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        quantization.load_activation_scales(TEXT_CONFIG, _weights())


def test_committed_scales_cover_the_pinned_checkpoint():
    path = Path(quantization.__file__).parent / quantization.ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    assert table, "the family ships calibrated activation scales"
    pinned = {
        "hidden_size": 512,
        "num_hidden_layers": 6,
        "intermediate_size": 2048,
        "num_attention_heads": 8,
        "vocab_size": 49408,
        "max_position_embeddings": 77,
        "use_repmixer_blocks": True,
    }
    expected = set(quantization.projection_names(pinned))
    for key, scales in table.items():
        assert key.startswith("sam3-litetext-h512-l6-i2048-n8-v49408-s77-")
        assert set(scales) == expected
        assert all(value is None or value > 0 for value in scales.values())


def test_calibration_prompts_are_deterministic_and_unique():
    prompts = calibrate_fp8_scales.calibration_prompts()
    assert len(prompts) == 290 and len(set(prompts)) == len(prompts)
    assert prompts == calibrate_fp8_scales.calibration_prompts()
    assert all(prompt.strip() == prompt and prompt for prompt in prompts)


def test_calibration_maps_every_linear_to_its_scale_owner():
    owner = calibrate_fp8_scales._projection_modules(TEXT_CONFIG)
    assert owner["text_encoder.layers.1.self_attn.q_proj"] == "text_encoder.layers.1.self_attn.qkv"
    assert owner["text_encoder.layers.2.self_attn.v_proj"] == "text_encoder.layers.2.self_attn.qkv"
    assert owner["text_encoder.layers.1.mlp.fc1"] == "text_encoder.layers.1.mlp.fc1"
    assert set(owner.values()) == set(quantization.projection_names(TEXT_CONFIG))
    assert "text_encoder.layers.0.mlp.fc1" not in owner


def test_calibration_applies_the_outlier_rule():
    amax = {name: 1.0 for name in quantization.projection_names(TEXT_CONFIG)}
    scales = calibrate_fp8_scales.scales_from_amax(amax, TEXT_CONFIG)
    assert all(value == pytest.approx(1.0 / quantization.FP8_E4M3_MAX) for value in scales.values())
    amax["text_encoder.layers.1.mlp.fc2"] = 1000.0
    scales = calibrate_fp8_scales.scales_from_amax(amax, TEXT_CONFIG)
    assert scales["text_encoder.layers.1.mlp.fc2"] is None
    assert scales["text_encoder.layers.2.mlp.fc2"] is not None
    amax["text_encoder.layers.1.mlp.fc2"] = 0.0
    with pytest.raises(RuntimeError, match="no activation range"):
        calibrate_fp8_scales.scales_from_amax(amax, TEXT_CONFIG)
