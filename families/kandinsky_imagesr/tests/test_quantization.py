# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for the kandinsky_imagesr FP8 recipe, scales and calibration helpers."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from families.kandinsky_imagesr import quantization as quant
from families.kandinsky_imagesr.calibrate_scales import is_calibration_row, scales_from_amax

CFG = SimpleNamespace(model_dim=64, ff_dim=256, num_visual_blocks=2, baked_latent_size=128)


class _Store:
    def __init__(self, headers=None):
        self.headers = headers or {
            "visual_embeddings.in_layer.weight": ("BF16", (64, 64)),
            "out_layer.out_layer.weight": ("BF16", (64, 64)),
        }

    def read_f32(self, name):
        value = 1.0 if name.startswith("visual") else -2.0
        return np.full((4, 4), value, dtype=np.float32)


def _scales(value=0.01):
    return {name: value for name in quant.projection_names(CFG.num_visual_blocks)}


def test_recipe_names_and_kind():
    names = quant.projection_names(2)
    assert len(names) == 2 * len(quant.STEMS)
    assert names[0] == "visual_transformer_blocks.0.self_attention.to_query"
    assert not any(name.endswith("out_layer") and "attention" in name for name in names)
    assert quant.projection_kind(names[-1]) == "feed_forward.out_layer"
    with pytest.raises(ValueError):
        quant.projection_kind("out_layer.out_layer")


def test_model_key_and_weight_sums():
    assert quant.model_key(CFG) == "kandinsky_imagesr-d64-f256-b2-l128"
    assert quant.weight_sums(_Store()) == [16.0, 32.0]


def test_null_scale_keeps_projection_bf16():
    scales = _scales()
    first = quant.projection_names(2)[0]
    scales[first] = None
    result = quant.quantized_projections("fp8", CFG, _Store(), scales)
    assert first not in result
    assert len(result) == len(scales) - 1
    assert set(result.values()) == {0.01}


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf"), True, "0.1"])
def test_bad_scale_rejected(bad):
    scales = _scales()
    scales[quant.projection_names(2)[1]] = bad
    with pytest.raises(ValueError):
        quant.validated_scales(scales, 2)


def test_scales_must_match_model():
    scales = _scales()
    scales.pop(quant.projection_names(2)[0])
    with pytest.raises(ValueError, match="missing"):
        quant.validated_scales(scales, 2)
    with pytest.raises(ValueError, match="unexpected"):
        quant.validated_scales({**_scales(), "visual_transformer_blocks.9.x": 0.1}, 2)
    with pytest.raises(TypeError):
        quant.validated_scales([], 2)


def test_unknown_format_and_quantized_checkpoint_rejected():
    with pytest.raises(ValueError, match="quantization must be one of"):
        quant.quantized_projections("nvfp4", CFG, _Store(), _scales())
    quantized = _Store(
        {"visual_transformer_blocks.0.self_attention.to_query.weight": ("F8_E4M3", (4, 4))}
    )
    with pytest.raises(ValueError, match="already quantized"):
        quant.quantized_projections("fp8", CFG, quantized, _scales())
    scaled = _Store(
        {"visual_transformer_blocks.0.self_attention.to_query.weight_scale": ("F32", ())}
    )
    with pytest.raises(ValueError, match="already quantized"):
        quant.reject_quantized_checkpoint(scaled)


def test_load_scales_checks_model_and_weights(tmp_path):
    path = tmp_path / "scales.json"
    payload = {"model": quant.model_key(CFG), "weight_abs_sums": [16.0, 32.0], "scales": _scales()}
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert quant.load_scales(CFG, _Store(), path) == _scales()
    path.write_text(json.dumps({**payload, "weight_abs_sums": [16.0, 33.0]}), encoding="utf-8")
    with pytest.raises(ValueError, match="calibrate_scales.py"):
        quant.load_scales(CFG, _Store(), path)
    path.write_text(json.dumps({**payload, "model": "other"}), encoding="utf-8")
    with pytest.raises(ValueError, match="calibrate_scales.py"):
        quant.load_scales(CFG, _Store(), path)


def test_packaged_scales_cover_the_recipe():
    payload = json.loads(quant.SCALES_PATH.read_text(encoding="utf-8"))
    blocks = int(payload["model"].split("-b")[1].split("-")[0])
    scales = quant.validated_scales(payload["scales"], blocks)
    assert payload["model"].startswith("kandinsky_imagesr-d")
    assert len(payload["weight_abs_sums"]) == 2
    assert sum(value is not None for value in scales.values()) > 0.9 * len(scales)


def test_fp8_weight_round_trip():
    pytest.importorskip("ml_dtypes")
    rng = np.random.default_rng(0)
    weight = rng.standard_normal((32, 48)).astype(np.float32)
    data, scale = quant.fp8_weight(weight)
    assert data.shape == weight.shape
    assert scale == pytest.approx(float(np.abs(weight).max()) / 448.0)
    restored = data.astype(np.float32) * scale
    assert np.max(np.abs(restored - weight)) <= 0.07 * float(np.abs(weight).max())
    with pytest.raises(ValueError):
        quant.fp8_weight(np.zeros((2, 2), dtype=np.float32))


def test_calibration_helpers():
    assert not is_calibration_row(0)
    assert is_calibration_row(1)
    names = quant.projection_names(5)
    amax = dict.fromkeys(names, 1.0)
    amax[names[0]] = 100.0
    amax[names[5]] = 0.0
    scales = scales_from_amax(amax)
    assert scales[names[0]] is None
    assert scales[names[5]] is None
    assert scales[names[1]] == pytest.approx(1.0 / 448.0)
