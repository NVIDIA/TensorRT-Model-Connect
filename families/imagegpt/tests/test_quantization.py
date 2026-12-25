# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of ImageGPT: weight quantization, scale table, build options."""

from dataclasses import replace
import json
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest

from families.imagegpt import calibrate_fp8_scales, quantization
from families.imagegpt.model import build
from tensorrt_model_connect import BuildRequest

_CFG = {"n_embd": 8, "n_head": 2, "n_layer": 2, "n_positions": 4, "vocab_size": 5}


def _weights(rng):
    weights = {"transformer.wte.weight": rng.standard_normal((5, 8)).astype(np.float32)}
    for index in range(2):
        prefix = f"transformer.h.{index}.mlp"
        weights[f"{prefix}.c_fc.weight"] = rng.standard_normal((8, 32)).astype(np.float32)
        weights[f"{prefix}.c_proj.weight"] = rng.standard_normal((32, 8)).astype(np.float32)
    return weights


def _table(value=0.01):
    return dict.fromkeys(quantization.projection_names(_CFG), value)


def test_weight_quantization_round_trips_within_e4m3_precision():
    weight = np.random.default_rng(0).standard_normal((32, 8)).astype(np.float32)
    quantized = quantization.quantize_fp8_weight(weight)
    assert quantized.packed.shape == (32, 8) and quantized.packed.dtype == np.uint8
    assert quantized.weight_scale == pytest.approx(np.abs(weight).max() / 448)
    restored = quantized.packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32)
    restored *= quantized.weight_scale
    # e4m3 keeps 3 mantissa bits: relative error at most 2**-4 above the subnormal range.
    np.testing.assert_allclose(restored, weight, rtol=2**-4, atol=quantized.weight_scale)
    with pytest.raises(ValueError, match="amax"):
        quantization.quantize_fp8_weight(np.zeros((4, 4), np.float32))


def test_recipe_is_the_feed_forward_linears_of_every_layer():
    assert quantization.projection_names(_CFG) == [
        "transformer.h.0.mlp.c_fc",
        "transformer.h.0.mlp.c_proj",
        "transformer.h.1.mlp.c_fc",
        "transformer.h.1.mlp.c_proj",
    ]


def test_committed_scales_cover_the_recipe():
    path = Path(quantization.__file__).parent / quantization.ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text())
    assert table, "no calibrated checkpoint"
    for key, scales in table.items():
        assert key.startswith("imagegpt-d512-l24-h8-i2048-v513-")
        assert sorted(scales) == sorted(quantization.projection_names({"n_layer": 24}))
        assert all(value is None or 2**-14 <= value < 1 for value in scales.values())


def test_quant_context_quantizes_every_recipe_projection_with_a_scale():
    weights = _weights(np.random.default_rng(0))
    table = {**_table(), "transformer.h.1.mlp.c_proj": None}
    context = quantization.quant_context(_CFG, weights, "fp8", precision="fp16", scales=table)
    assert sorted(context.weights) == sorted(set(table) - {"transformer.h.1.mlp.c_proj"})
    assert context.should_quantize("transformer.h.0.mlp.c_fc")
    assert not context.should_quantize("transformer.h.1.mlp.c_proj")
    assert not context.should_quantize("transformer.h.0.attn.c_attn")


def test_quant_context_refuses_wrong_requests():
    weights = _weights(np.random.default_rng(0))
    table = _table()
    with pytest.raises(ValueError, match="fp16"):
        quantization.quant_context(_CFG, weights, "fp8", precision="fp32", scales=table)
    with pytest.raises(NotImplementedError, match="nvfp4"):
        quantization.quant_context(_CFG, weights, "nvfp4", precision="fp16", scales=table)
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        quantization.quant_context(_CFG, weights, "fp8", precision="fp16")
    quantized = {**weights, "transformer.h.0.mlp.c_fc.weight_scale": np.ones(1, np.float32)}
    with pytest.raises(ValueError, match="already quantized"):
        quantization.quant_context(_CFG, quantized, "fp8", precision="fp16", scales=table)
    missing = dict(table)
    del missing["transformer.h.0.mlp.c_fc"]
    with pytest.raises(ValueError, match="no activation scale"):
        quantization.quant_context(_CFG, weights, "fp8", precision="fp16", scales=missing)
    extra = {**table, "transformer.h.0.attn.c_attn": 0.01}
    with pytest.raises(ValueError, match="not a recipe projection"):
        quantization.quant_context(_CFG, weights, "fp8", precision="fp16", scales=extra)
    with pytest.raises(ValueError, match="2\\*\\*-14"):
        quantization.quant_context(
            _CFG,
            weights,
            "fp8",
            precision="fp16",
            scales={**table, "transformer.h.0.mlp.c_fc": 0.0},
        )


@pytest.mark.parametrize(
    "changes", [{"quantization": "fp8", "precision": "fp32"}, {"quantization": "nvfp4"}]
)
def test_unsupported_quantized_requests_fail_before_loading_checkpoint(tmp_path, changes):
    request = BuildRequest(
        tmp_path, tmp_path / "model.bundle", "imagegpt", "image_to_token_features", "fp16"
    )
    with pytest.raises((ValueError, NotImplementedError)):
        build(replace(request, **changes), None)


def test_calibration_marks_outliers_and_keeps_rows_for_evaluation():
    amax = {f"transformer.h.{index}.mlp.c_proj": 10.0 for index in range(5)}
    amax["transformer.h.4.mlp.c_proj"] = 500.0
    amax["transformer.h.0.mlp.c_fc"] = 0.0
    table = calibrate_fp8_scales.mark_outliers(amax)
    assert table["transformer.h.0.mlp.c_proj"] == pytest.approx(10.0 / 448)
    assert table["transformer.h.4.mlp.c_proj"] is None
    assert table["transformer.h.0.mlp.c_fc"] is None
    assert calibrate_fp8_scales.kind_of("transformer.h.13.mlp.c_fc") == "mlp.c_fc"
    rows = [row for row in range(36) if calibrate_fp8_scales.is_calibration_row(row)]
    assert len(rows) == 33 and 0 not in rows and 12 not in rows
