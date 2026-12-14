# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CANINE-C FP8 self-quantization: recipe, scale file and refusals."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

ml_dtypes = pytest.importorskip("ml_dtypes")

from families.canine import calibrate_fp8_scales as calibration  # noqa: E402
from families.canine import quantization as Q  # noqa: E402


def _table(value=0.5, **overrides):
    table = {Q.projection_name(layer, p): value for layer in Q.LAYERS for p in Q.PROJECTIONS}
    table.update(overrides)
    return table


def test_committed_scale_file_covers_every_projection():
    table = json.loads((Path(Q.__file__).parent / Q.ACTIVATION_SCALES_FILENAME).read_text())
    assert set(table) == {Q.SCALE_KEY}
    entries = table[Q.SCALE_KEY]
    assert len(Q.LAYERS) == 14
    assert set(entries) == set(_table())
    assert all(isinstance(v, float) and 0 < v < 1 for v in entries.values())
    # query, key and value read one tensor, so the calibration gives them one scale.
    for layer in Q.LAYERS:
        assert len({entries[Q.projection_name(layer, p)] for p in Q.GEMMS[0]}) == 1
    assert len(Q.gemm_input_scales(entries)) == 14 * len(Q.PROJECTIONS)


def test_unknown_model_config_asks_for_calibration():
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        Q.load_activation_scales("canine-h64-l2")


def test_fp8_weight_has_one_scale_per_output_channel():
    rng = np.random.default_rng(0)
    weight = rng.standard_normal((8, 32)).astype(np.float32)
    weight[3] *= 100
    weight[5] = 0
    packed, scale = Q.quantize_fp8_weight(weight)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    assert scale.shape == (8,) and scale.dtype == np.float32
    np.testing.assert_allclose(scale[3], np.abs(weight[3]).max() / 448.0, rtol=1e-6)
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale[:, None]
    amax = np.abs(weight).max(axis=1, keepdims=True)
    assert (np.abs(restored - weight) <= amax / 16).all()
    assert (restored[5] == 0).all()
    with pytest.raises(ValueError):
        Q.quantize_fp8_weight(np.full((2, 4), np.nan, np.float32))
    with pytest.raises(ValueError):
        Q.quantize_fp8_weight(np.ones(4, np.float32))


def test_near_zero_channel_keeps_a_positive_weight_scale():
    weight = np.zeros((2, 16), np.float32)
    weight[0, 3] = 1e-30  # amax / 448 underflows to zero without the floor
    weight[1] = 1.0
    packed, scale = Q.quantize_fp8_weight(weight)
    assert scale[0] == np.float32(Q.WEIGHT_SCALE_FLOOR) and scale[1] == np.float32(1 / 448)
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale[:, None]
    assert np.isfinite(restored).all() and (restored[0] == 0).all()


def test_gemm_scales_share_the_largest_value():
    table = _table(0.25, **{"encoder.layer.1.attention.self.key": 0.5})
    scales = Q.gemm_input_scales(table)
    assert set(scales) == set(table)
    names = (f"encoder.layer.1.attention.self.{p}" for p in ("query", "key", "value"))
    assert {scales[name] for name in names} == {0.5}
    assert scales["encoder.layer.1.output.dense"] == 0.25


def test_null_scale_keeps_the_gemm_fp16():
    table = _table(
        **{
            "final_char_encoder.layer.0.attention.self.value": None,
            "encoder.layer.0.output.dense": None,
        }
    )
    scales = Q.gemm_input_scales(table)
    assert "final_char_encoder.layer.0.attention.self.query" not in scales
    assert "encoder.layer.0.output.dense" not in scales
    assert len(scales) == 14 * len(Q.PROJECTIONS) - 4


@pytest.mark.parametrize(
    "table",
    [
        _table(**{"encoder.layer.0.output.dense": 0.0}),
        _table(**{"encoder.layer.0.output.dense": float("nan")}),
        _table(**{"encoder.layer.0.output.dense": "0.5"}),
        _table(**{"encoder.layer.0.output.dense": True}),
        {k: v for k, v in _table().items() if k != "encoder.layer.1.attention.self.value"},
    ],
)
def test_bad_or_missing_scales_are_refused(table):
    with pytest.raises(ValueError):
        Q.gemm_input_scales(table)


def test_all_null_scales_are_refused():
    with pytest.raises(RuntimeError, match="matched no projection"):
        Q.gemm_input_scales(_table(None))


def test_quantized_checkpoint_is_refused(tmp_path):
    plain = ["encoder.layer.0.output.dense.weight"]
    Q.reject_quantized_checkpoint({}, tmp_path, plain)
    with pytest.raises(ValueError, match="already quantized"):
        Q.reject_quantized_checkpoint({}, tmp_path, plain + ["encoder.layer.0.input_scale"])
    with pytest.raises(ValueError, match="already quantized"):
        Q.reject_quantized_checkpoint(
            {"quantization_config": {"quant_algo": "FP8"}}, tmp_path, plain
        )
    (tmp_path / "hf_quant_config.json").write_text("{}")
    with pytest.raises(ValueError, match="already quantized"):
        Q.reject_quantized_checkpoint({}, tmp_path, plain)


def test_build_engine_refuses_fp8_in_fp32():
    pytest.importorskip("tensorrt")
    from families.canine.model import _build_engine

    with pytest.raises(ValueError, match="requires precision fp16"):
        _build_engine(None, 8, False, "fp32", {"encoder.layer.0.output.dense": 1.0})


def test_calibration_names_and_outliers():
    assert (
        calibration.module_projection("encoder.layer.7.attention.self.key")
        == "encoder.layer.7.attention.self.key"
    )
    assert (
        calibration.module_projection("initial_char_encoder.layer.0.attention.output.dense")
        == "initial_char_encoder.layer.0.attention.output.dense"
    )
    assert calibration.module_projection("encoder.layer.7.output.dense") == (
        "encoder.layer.7.output.dense"
    )
    assert calibration.module_projection("encoder.layer.7.output.LayerNorm") is None
    assert calibration.module_projection("pooler.dense") is None
    assert calibration.module_projection("projection.conv") is None
    kept, excluded = calibration.split_outlier_scales(
        {f"encoder.layer.{i}.output.dense": 1.0 for i in range(9)}
        | {"encoder.layer.9.output.dense": 30.0, "encoder.layer.0.intermediate.dense": 30.0}
    )
    assert excluded == ["encoder.layer.9.output.dense"] and len(kept) == 10


@pytest.mark.parametrize("quantization", ["int4", "nvfp4"])
def test_build_refuses_other_formats(tmp_path, quantization):
    from tensorrt_model_connect import BuildRequest

    from families.canine.model import build

    request = BuildRequest(
        tmp_path,
        tmp_path / "out.bundle",
        "canine",
        "text_to_token_features",
        "fp16",
        quantization=quantization,
    )
    with pytest.raises(NotImplementedError, match="quantization"):
        build(request, None)
