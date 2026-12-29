# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the MiniCPM3 decoder: recipe, scales and rejected inputs."""

import json
from pathlib import Path
import statistics

import numpy as np
import pytest

from families.minicpm3 import calibrate_scales, quantization
from families.minicpm3.quantization import (
    ACTIVATION_AMAX_FILENAME,
    FP8_RECIPE,
    PROJECTIONS,
    WEIGHT_SCALE_FLOOR,
    decoder_quantization,
    quantize_fp8_weight,
    scale_key,
)

TABLE = json.loads((Path(quantization.__file__).parent / ACTIVATION_AMAX_FILENAME).read_text())
CONFIG = {"hidden_size": 2560, "num_hidden_layers": 62, "intermediate_size": 6400}
KEY = "minicpm3-h2560-l62-i6400"
OUTLIERS = {"model.layers.14.mlp.down_proj", "model.layers.59.mlp.down_proj"}


def _norm(head=None):
    norm = np.ones(2560, np.float32)
    norm[:8] = TABLE[KEY]["final_norm_head"] if head is None else head
    return norm


def test_fp8_weight_scale_is_amax_over_448_and_round_trips():
    import torch

    weight = np.random.default_rng(0).standard_normal((32, 48)).astype(np.float32)
    packed, scale = quantize_fp8_weight(weight)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    assert scale == pytest.approx(float(np.abs(weight).max()) / 448)
    restored = torch.from_numpy(packed).view(torch.float8_e4m3fn).float().numpy() * scale
    np.testing.assert_allclose(restored, weight, rtol=2**-4, atol=scale * 2**-9)


def test_fp8_weight_scale_has_a_floor_and_rejects_nonfinite_weights():
    packed, scale = quantize_fp8_weight(np.zeros((4, 16), np.float32))
    assert scale == WEIGHT_SCALE_FLOOR and not packed.any()
    weight = np.ones((4, 16), np.float32)
    weight[1, 3] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        quantize_fp8_weight(weight)


def test_recipe_quantizes_every_projection_except_outliers():
    context = decoder_quantization(CONFIG, _norm(), "fp8")
    expected = {f"model.layers.{l}.{stem}" for l in range(62) for stem in FP8_RECIPE} - OUTLIERS
    assert set(context.input_amax) == expected
    assert all(np.isfinite(value) and value > 0 for value in context.input_amax.values())


def test_activation_file_covers_every_projection_and_marks_outliers():
    assert scale_key(CONFIG) == KEY
    table = TABLE[KEY]["input_amax"]
    assert set(table) == {f"model.layers.{l}.{stem}" for l in range(62) for stem in PROJECTIONS}
    assert {name for name, value in table.items() if value is None} == OUTLIERS
    for stem in PROJECTIONS:
        values = [v for n, v in table.items() if n.endswith("." + stem) and v is not None]
        assert max(values) <= calibrate_scales.OUTLIER_RATIO * statistics.median(values)


def test_unknown_checkpoint_and_quantization_are_rejected():
    with pytest.raises(NotImplementedError, match="calibrate_scales"):
        decoder_quantization(CONFIG, _norm([1.0] * 8), "fp8")
    with pytest.raises(NotImplementedError, match="calibrate_scales"):
        decoder_quantization({**CONFIG, "num_hidden_layers": 40}, _norm(), "fp8")
    with pytest.raises(ValueError, match="none or fp8"):
        decoder_quantization(CONFIG, _norm(), "nvfp4")


def test_calibration_outlier_rule_and_module_names():
    amax = {f"model.layers.{l}.{stem}": 1.0 for l in range(3) for stem in PROJECTIONS}
    amax["model.layers.2.mlp.down_proj"] = 21.0
    result = calibrate_scales.drop_outliers(amax)
    assert [name for name, value in result.items() if value is None] == [
        "model.layers.2.mlp.down_proj"
    ]
    assert calibrate_scales._MODULE.match("model.layers.7.self_attn.kv_a_proj_with_mqa")
    assert not calibrate_scales._MODULE.match("model.layers.7.self_attn.kv_a_layernorm")
