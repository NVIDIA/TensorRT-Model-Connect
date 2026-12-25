# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FP8 self-quantization of the Higgs TTS 2 decoder: recipe, scales and rejected inputs."""

import json
from pathlib import Path
import statistics

import numpy as np
import pytest

from families.higgs_audio_v2 import calibrate_scales, quantization
from families.higgs_audio_v2.quantization import (
    ACTIVATION_AMAX_FILENAME,
    FP8_RECIPE,
    PROJECTIONS,
    WEIGHT_SCALE_FLOOR,
    decoder_quantization,
    quantize_fp8_weight,
    scale_key,
)

TABLE = json.loads((Path(quantization.__file__).parent / ACTIVATION_AMAX_FILENAME).read_text())
CONFIG = dict(hidden_size=3072, num_hidden_layers=28, intermediate_size=8192)
KEY = "higgs_audio_v2-h3072-l28-i8192"
# Text down projection of layer 1 and audio down projections of layers 1, 4, 26 and 27.
OUTLIERS = {
    "model.layers.1.mlp.down_proj",
    "model.layers.1.audio_mlp.down_proj",
    "model.layers.4.audio_mlp.down_proj",
    "model.layers.26.audio_mlp.down_proj",
    "model.layers.27.audio_mlp.down_proj",
}


def _norm(head=None):
    norm = np.ones(3072, np.float32)
    norm[:8] = TABLE[KEY]["final_norm_head"] if head is None else head
    return norm


def test_fp8_weight_scale_is_amax_over_448_and_round_trips():
    import ml_dtypes

    weight = np.random.default_rng(0).standard_normal((32, 48)).astype(np.float32)
    packed, scale = quantize_fp8_weight(weight)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    assert scale == pytest.approx(float(np.abs(weight).max()) / 448)
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    np.testing.assert_allclose(restored, weight, rtol=2**-4, atol=scale * 2**-9)


def test_fp8_weight_scale_has_a_floor_and_rejects_nonfinite_weights():
    packed, scale = quantize_fp8_weight(np.zeros((4, 16), np.float32))
    assert scale == WEIGHT_SCALE_FLOOR and not packed.any()
    weight = np.ones((4, 16), np.float32)
    weight[1, 3] = np.inf
    with pytest.raises(ValueError, match="nonfinite"):
        quantize_fp8_weight(weight)


def test_recipe_quantizes_the_feed_forward_blocks_except_outliers():
    context = decoder_quantization(CONFIG, _norm(), "fp8")
    expected = {
        f"model.layers.{layer}.{stem}" for layer in range(28) for stem in FP8_RECIPE
    } - OUTLIERS
    assert set(context.input_amax) == expected
    assert not any(".self_attn." in name for name in context.input_amax)
    assert all(np.isfinite(value) and value > 0 for value in context.input_amax.values())


def test_activation_file_covers_every_projection_and_marks_outliers():
    assert scale_key(CONFIG) == KEY
    table = TABLE[KEY]["input_amax"]
    assert set(table) == {f"model.layers.{l}.{stem}" for l in range(28) for stem in PROJECTIONS}
    assert {name for name, value in table.items() if value is None} == OUTLIERS
    for stem in PROJECTIONS:
        values = [v for n, v in table.items() if n.endswith("." + stem) and v is not None]
        assert max(values) <= calibrate_scales.OUTLIER_RATIO * statistics.median(values)


def test_unknown_checkpoint_and_quantization_are_rejected():
    with pytest.raises(NotImplementedError, match="calibrate_scales"):
        decoder_quantization(CONFIG, _norm([1.0] * 8), "fp8")
    with pytest.raises(NotImplementedError, match="calibrate_scales"):
        decoder_quantization({**CONFIG, "num_hidden_layers": 2}, _norm(), "fp8")
    with pytest.raises(ValueError, match="none or fp8"):
        decoder_quantization(CONFIG, _norm(), "nvfp4")


def test_calibration_outlier_rule():
    amax = {f"model.layers.{l}.{stem}": 1.0 for l in range(3) for stem in PROJECTIONS}
    amax["model.layers.2.mlp.down_proj"] = 21.0
    result = calibrate_scales.drop_outliers(amax)
    assert result["model.layers.2.mlp.down_proj"] is None
    assert sum(value is None for value in result.values()) == 1
    assert calibrate_scales._MODULE.match("model.layers.7.audio_mlp.up_proj")
    assert not calibrate_scales._MODULE.match("model.layers.7.audio_mlp.up_proj.weight")
