# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""LongT5 FP8 self-quantization: recipe, scale file and refusals."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

ml_dtypes = pytest.importorskip("ml_dtypes")

from families.longt5 import calibrate_fp8_scales as calibration  # noqa: E402
from families.longt5 import quantization as Q  # noqa: E402
from families.longt5.config import LongT5Config  # noqa: E402

KEY = "longt5-h768-e12-d12-f2048-v32128"
CONFIG = LongT5Config()
SMALL = replace(CONFIG, encoder_layers=1, decoder_layers=1)
ENC = "encoder.block.0.layer.0.TransientGlobalSelfAttention"
SELF = "decoder.block.0.layer.0.SelfAttention"
CROSS = "decoder.block.0.layer.1.EncDecAttention"


def _table(config, value=0.5, **overrides):
    table = dict.fromkeys(Q.projections(config), value)
    table.update(overrides)
    return table


def test_scale_key_of_the_checkpoint():
    assert Q.scale_key(CONFIG) == KEY


def test_recipe_covers_every_projection_of_both_stacks():
    names = Q.projections(CONFIG)
    assert len(names) == len(set(names)) == 12 * 7 + 12 * 11
    assert "lm_head" not in names and "shared" not in names
    assert {f"{ENC}.k", f"{ENC}.v"} in [set(group) for group in Q.gemms(CONFIG)]
    assert (f"{SELF}.q", f"{SELF}.k", f"{SELF}.v") in Q.gemms(CONFIG)
    assert (f"{CROSS}.k", f"{CROSS}.v") in Q.gemms(CONFIG)


def test_committed_scale_file_covers_every_projection():
    table = json.loads((Path(Q.__file__).parent / Q.ACTIVATION_SCALES_FILENAME).read_text())
    assert set(table) == {KEY}
    entries = table[KEY]
    assert list(entries) == Q.projections(CONFIG)
    assert all(isinstance(v, float) and 0 < v < 100 for v in entries.values())
    assert len(Q.gemm_input_scales(CONFIG, entries)) == len(entries)


def test_unknown_model_config_asks_for_calibration():
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        Q.load_activation_scales(SMALL)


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


def test_projections_of_one_input_share_the_largest_scale():
    table = _table(SMALL, 0.25, **{f"{SELF}.v": 0.5})
    scales = Q.gemm_input_scales(SMALL, table)
    assert set(scales) == set(table)
    assert {scales[f"{SELF}.{p}"] for p in "qkv"} == {0.5}
    assert scales[f"{CROSS}.q"] == 0.25


def test_null_scale_keeps_the_group_bf16():
    table = _table(SMALL, **{f"{CROSS}.v": None, f"{ENC}.o": None})
    scales = Q.gemm_input_scales(SMALL, table)
    assert f"{CROSS}.k" not in scales and f"{ENC}.o" not in scales
    assert len(scales) == len(table) - 3


@pytest.mark.parametrize(
    "overrides",
    [
        {f"{ENC}.q": 0.0},
        {f"{ENC}.q": float("nan")},
        {f"{ENC}.q": "0.5"},
        {f"{ENC}.q": True},
    ],
)
def test_bad_scales_are_refused(overrides):
    with pytest.raises(ValueError):
        Q.gemm_input_scales(SMALL, _table(SMALL, **overrides))


def test_missing_scale_is_refused():
    table = _table(SMALL)
    del table[f"{SELF}.k"]
    with pytest.raises(ValueError, match="no entry"):
        Q.gemm_input_scales(SMALL, table)


def test_all_null_scales_are_refused():
    with pytest.raises(RuntimeError, match="matched no projection"):
        Q.gemm_input_scales(SMALL, _table(SMALL, None))


def _checkpoint(directory: Path, names, config=None):
    from safetensors.numpy import save_file

    directory.mkdir()
    (directory / "config.json").write_text(json.dumps(config or {}))
    save_file({name: np.zeros(2, np.float32) for name in names}, directory / "model.safetensors")
    return directory


def test_quantized_checkpoint_is_refused(tmp_path):
    plain = ["encoder.block.0.layer.1.DenseReluDense.wo.weight"]
    Q.reject_quantized_checkpoint(_checkpoint(tmp_path / "plain", plain))
    scaled = _checkpoint(
        tmp_path / "scaled", plain + ["encoder.block.0.layer.1.DenseReluDense.wo.input_scale"]
    )
    with pytest.raises(ValueError, match="already quantized"):
        Q.reject_quantized_checkpoint(scaled)
    configured = _checkpoint(
        tmp_path / "configured", plain, {"quantization_config": {"quant_algo": "FP8"}}
    )
    with pytest.raises(ValueError, match="already quantized"):
        Q.reject_quantized_checkpoint(configured)


@pytest.mark.parametrize(
    ("update", "error", "match"),
    [
        ({"quantization": "int4"}, NotImplementedError, "quantization"),
        ({"quantization": "nvfp4"}, NotImplementedError, "quantization"),
        ({"precision": "fp32"}, ValueError, "quantization"),
        ({"precision": "fp16", "quantization": None}, ValueError, "bf16 and fp32"),
    ],
)
def test_build_refuses_unsupported_requests(tmp_path, update, error, match):
    from tensorrt_model_connect import BuildRequest

    from families.longt5.model import build

    values = dict(
        model_dir=tmp_path,
        output_path=tmp_path / "longt5.bundle",
        family="longt5",
        task="conditional_text_generation",
        backend="trt",
        precision="bf16",
        quantization="fp8",
        max_sequence_length=4096,
    )
    values.update(update)
    with pytest.raises(error, match=match):
        build(BuildRequest(**values), None)


def test_calibration_names_and_outliers():
    names = set(Q.projections(CONFIG))
    assert calibration.module_projection(f"{ENC}.k", names) == f"{ENC}.k"
    assert calibration.module_projection(f"model.{CROSS}.v", names) == f"{CROSS}.v"
    assert calibration.module_projection("lm_head", names) is None
    assert calibration.module_projection("encoder.block.0.layer.0.layer_norm", names) is None
    enc_wo = "encoder.block.{}.layer.1.DenseReluDense.wo"
    dec_wo = "decoder.block.{}.layer.2.DenseReluDense.wo"
    scales = {enc_wo.format(i): 1.0 for i in range(9)}
    scales |= {enc_wo.format(9): 30.0, dec_wo.format(0): 30.0, dec_wo.format(1): 30.0}
    kept, excluded = calibration.split_outlier_scales(scales)
    assert excluded == [enc_wo.format(9)] and len(kept) == 11
