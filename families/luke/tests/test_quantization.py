# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""LUKE FP8 self-quantization: recipe, scale file and refusals."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

ml_dtypes = pytest.importorskip("ml_dtypes")

from families.luke import calibrate_fp8_scales as calibration  # noqa: E402
from families.luke import quantization as Q  # noqa: E402

KEY = "luke-h1024-l24-i4096-e500000"
CONFIG = {
    "hidden_size": 1024,
    "num_hidden_layers": 24,
    "intermediate_size": 4096,
    "entity_vocab_size": 500000,
}


def _table(layers, value=0.5, **overrides):
    table = {Q.projection_name(i, p): value for i in range(layers) for p in Q.PROJECTIONS}
    table.update(overrides)
    return table


def test_scale_key_of_the_checkpoint():
    assert Q.scale_key(CONFIG) == KEY


def test_committed_scale_file_covers_every_projection():
    table = json.loads((Path(Q.__file__).parent / Q.ACTIVATION_SCALES_FILENAME).read_text())
    assert set(table) == {KEY}
    entries = table[KEY]
    assert set(entries) == {Q.projection_name(i, p) for i in range(24) for p in Q.PROJECTIONS}
    assert all(isinstance(v, float) and 0 < v < 1 for v in entries.values())
    # key and value read one tensor, so the calibration gives them one scale.
    for i in range(24):
        assert len({entries[Q.projection_name(i, p)] for p in Q.GEMMS[0]}) == 1
    assert len(Q.gemm_input_scales(CONFIG, entries)) == 24 * len(Q.PROJECTIONS)
    # The two entity-row queries are not part of the recipe.
    assert not any("e2w_query" in name or "e2e_query" in name for name in entries)


def test_unknown_model_config_asks_for_calibration():
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        Q.load_activation_scales(CONFIG | {"num_hidden_layers": 2})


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
    table = _table(2, 0.25, **{"layer.1.attention.self.value": 0.5})
    scales = Q.gemm_input_scales({"num_hidden_layers": 2}, table)
    assert set(scales) == set(table)
    assert {scales[f"layer.1.attention.self.{p}"] for p in ("key", "value")} == {0.5}
    assert scales["layer.1.attention.self.w2e_query"] == 0.25
    assert scales["layer.1.output.dense"] == 0.25


def test_null_scale_keeps_the_gemm_fp16():
    table = _table(2, **{"layer.1.attention.self.value": None, "layer.0.output.dense": None})
    scales = Q.gemm_input_scales({"num_hidden_layers": 2}, table)
    assert "layer.1.attention.self.key" not in scales and "layer.0.output.dense" not in scales
    assert len(scales) == 2 * len(Q.PROJECTIONS) - 3


@pytest.mark.parametrize(
    "table",
    [
        _table(2, **{"layer.0.output.dense": 0.0}),
        _table(2, **{"layer.0.output.dense": float("nan")}),
        _table(2, **{"layer.0.output.dense": "0.5"}),
        _table(2, **{"layer.0.output.dense": True}),
        {k: v for k, v in _table(2).items() if k != "layer.1.attention.self.value"},
    ],
)
def test_bad_or_missing_scales_are_refused(table):
    with pytest.raises(ValueError):
        Q.gemm_input_scales({"num_hidden_layers": 2}, table)


def test_all_null_scales_are_refused():
    with pytest.raises(RuntimeError, match="matched no projection"):
        Q.gemm_input_scales({"num_hidden_layers": 1}, _table(1, None))


def test_quantized_checkpoint_is_refused(tmp_path):
    plain = ["luke.encoder.layer.0.output.dense.weight"]
    Q.reject_quantized_checkpoint({}, tmp_path, plain)
    with pytest.raises(ValueError, match="already quantized"):
        Q.reject_quantized_checkpoint({}, tmp_path, plain + ["luke.encoder.layer.0.input_scale"])
    with pytest.raises(ValueError, match="already quantized"):
        Q.reject_quantized_checkpoint(
            {"quantization_config": {"quant_algo": "FP8"}}, tmp_path, plain
        )
    (tmp_path / "hf_quant_config.json").write_text("{}")
    with pytest.raises(ValueError, match="already quantized"):
        Q.reject_quantized_checkpoint({}, tmp_path, plain)


@pytest.mark.parametrize(
    ("update", "error"),
    [
        ({"quantization": "int4"}, NotImplementedError),
        ({"quantization": "nvfp4"}, NotImplementedError),
        ({"precision": "fp32"}, ValueError),
    ],
)
def test_build_refuses_unsupported_quantization_requests(tmp_path, update, error):
    from tensorrt_model_connect import BuildRequest

    from families.luke.model import build

    values = dict(
        model_dir=tmp_path,
        output_path=tmp_path / "luke.bundle",
        family="luke",
        precision="fp16",
        task="text_entity_pair_to_relation_scores",
        quantization="fp8",
    )
    values.update(update)
    with pytest.raises(error, match="quantization"):
        build(BuildRequest(**values), None)


def test_calibration_names_and_outliers():
    assert (
        calibration.module_projection("luke.encoder.layer.7.attention.self.w2e_query")
        == "layer.7.attention.self.w2e_query"
    )
    assert (
        calibration.module_projection("luke.encoder.layer.7.attention.output.dense")
        == "layer.7.attention.output.dense"
    )
    assert calibration.module_projection("luke.encoder.layer.7.output.dense") == (
        "layer.7.output.dense"
    )
    assert calibration.module_projection("luke.encoder.layer.7.attention.self.e2e_query") is None
    assert calibration.module_projection("luke.encoder.layer.7.output.LayerNorm") is None
    assert calibration.module_projection("classifier") is None
    sentences = calibration.entity_pair_sentences(
        ["no spans here. The Eiffel Tower stands in Paris, near the Seine River today."], 1
    )
    assert sentences == [
        (
            "The Eiffel Tower stands in Paris, near the Seine River today.",
            [(27, 32), (43, 54)],
        )
    ]
    kept, excluded = calibration.split_outlier_scales(
        {f"layer.{i}.output.dense": 1.0 for i in range(9)}
        | {"layer.9.output.dense": 30.0, "layer.0.intermediate.dense": 30.0}
    )
    assert excluded == ["layer.9.output.dense"] and len(kept) == 10
