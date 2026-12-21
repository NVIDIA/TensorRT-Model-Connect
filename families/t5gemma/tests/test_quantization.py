# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""T5Gemma FP8 self-quantization: recipe, scale file and refusals."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

ml_dtypes = pytest.importorskip("ml_dtypes")

from families.t5gemma import calibrate_fp8_scales as calibration  # noqa: E402
from families.t5gemma import quantization as Q  # noqa: E402
from families.t5gemma.config import Config, ModuleConfig  # noqa: E402

KEY = "t5gemma-e2304x26-f9216-d2304x26-f9216-v256000"
_LAYERS = ("sliding_attention", "full_attention") * 13
_MODULE = ModuleConfig(
    hidden=2304,
    ffn=9216,
    vocab=256000,
    heads=8,
    kv_heads=4,
    head_dim=256,
    layers=_LAYERS,
    window=4096,
    epsilon=1e-6,
    theta=10000.0,
    scale=256**-0.5,
    attention_cap=50.0,
)
CONFIG = Config(
    encoder=_MODULE,
    decoder=_MODULE,
    sequence_length=128,
    decoder_start=2,
    eos=(1, 107),
    pad=0,
    logit_cap=30.0,
)
_SMALL_MODULE = replace(_MODULE, layers=_LAYERS[:1])
SMALL = replace(CONFIG, encoder=_SMALL_MODULE, decoder=_SMALL_MODULE)
ENC = "model.encoder.layers.0.self_attn"
SELF = "model.decoder.layers.0.self_attn"
CROSS = "model.decoder.layers.0.cross_attn"
MLP = "model.decoder.layers.0.mlp"


def _table(config, value=0.5, **overrides):
    table = dict.fromkeys(Q.projections(config), value)
    table.update(overrides)
    return table


def test_scale_key_of_the_checkpoint():
    assert Q.scale_key(CONFIG) == KEY


def test_recipe_covers_every_projection_of_both_stacks():
    names = Q.projections(CONFIG)
    assert len(names) == len(set(names)) == 26 * 7 + 26 * 11
    assert not [name for name in names if "embed" in name or "norm" in name]
    groups = Q.gemms(CONFIG)
    assert (f"{ENC}.q_proj", f"{ENC}.k_proj", f"{ENC}.v_proj") in groups
    assert (f"{SELF}.q_proj", f"{SELF}.k_proj", f"{SELF}.v_proj") in groups
    assert (f"{MLP}.gate_proj", f"{MLP}.up_proj") in groups
    assert (f"{CROSS}.q_proj",) in groups
    # The encoder engine computes the cross keys and values of all layers from one tensor.
    cross = [group for group in groups if f"{CROSS}.k_proj" in group]
    assert len(cross) == 1 and len(cross[0]) == 2 * 26


def test_committed_scale_file_covers_every_projection():
    table = json.loads((Path(Q.__file__).parent / Q.ACTIVATION_SCALES_FILENAME).read_text())
    assert set(table) == {KEY}
    entries = table[KEY]
    assert list(entries) == Q.projections(CONFIG)
    values = [value for value in entries.values() if value is not None]
    assert all(isinstance(value, float) and 0 < value < 1000 for value in values)
    assert len(Q.gemm_input_scales(CONFIG, entries)) >= 0.9 * len(entries)


def test_unknown_model_config_asks_for_calibration():
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        Q.load_activation_scales(SMALL)


def test_fp8_weight_has_one_scale_per_output_row():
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


def test_near_zero_row_keeps_a_positive_weight_scale():
    weight = np.zeros((2, 16), np.float32)
    weight[0, 3] = 1e-30  # amax / 448 underflows to zero without the floor
    weight[1] = 1.0
    packed, scale = Q.quantize_fp8_weight(weight)
    assert scale[0] == np.float32(Q.WEIGHT_SCALE_FLOOR) and scale[1] == np.float32(1 / 448)
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale[:, None]
    assert np.isfinite(restored).all() and (restored[0] == 0).all()


def test_concatenated_fp8_weight_packing_is_row_identical():
    rng = np.random.default_rng(11)
    w_k = rng.standard_normal((6, 16)).astype(np.float32)
    w_v = rng.standard_normal((4, 16)).astype(np.float32)
    w_k[2] = 0.0
    pk, sk = Q.quantize_fp8_weight(w_k)
    pv, sv = Q.quantize_fp8_weight(w_v)
    p_all, s_all = Q.quantize_fp8_weight(np.concatenate([w_k, w_v], axis=0))
    np.testing.assert_array_equal(p_all, np.concatenate([pk, pv], axis=0))
    np.testing.assert_array_equal(s_all, np.concatenate([sk, sv], axis=0))


def test_projections_of_one_input_share_the_largest_scale():
    table = _table(SMALL, 0.25, **{f"{SELF}.v_proj": 0.5})
    scales = Q.gemm_input_scales(SMALL, table)
    assert set(scales) == set(table)
    assert {scales[f"{SELF}.{p}_proj"] for p in "qkv"} == {0.5}
    assert scales[f"{CROSS}.q_proj"] == 0.25


def test_null_scale_keeps_the_group_bf16():
    table = _table(SMALL, **{f"{CROSS}.v_proj": None, f"{ENC}.o_proj": None})
    scales = Q.gemm_input_scales(SMALL, table)
    assert f"{CROSS}.k_proj" not in scales and f"{ENC}.o_proj" not in scales
    assert len(scales) == len(table) - 3


@pytest.mark.parametrize("value", [0.0, -1.0, float("nan"), float("inf"), "0.5", True])
def test_bad_scales_are_refused(value):
    with pytest.raises(ValueError):
        Q.gemm_input_scales(SMALL, _table(SMALL, **{f"{ENC}.q_proj": value}))


def test_missing_scale_is_refused():
    table = _table(SMALL)
    del table[f"{SELF}.k_proj"]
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
    plain = [f"{MLP}.down_proj.weight"]
    Q.reject_quantized_checkpoint(_checkpoint(tmp_path / "plain", plain))
    scaled = _checkpoint(tmp_path / "scaled", plain + [f"{MLP}.down_proj.input_scale"])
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

    from families.t5gemma.model import build

    values = dict(
        model_dir=tmp_path,
        output_path=tmp_path / "t5gemma.bundle",
        family="t5gemma",
        task="conditional_text_generation",
        backend="trt",
        precision="bf16",
        quantization="fp8",
        max_sequence_length=128,
    )
    values.update(update)
    with pytest.raises(error, match=match):
        build(BuildRequest(**values), None)


def test_calibration_names_and_outliers():
    names = set(Q.projections(CONFIG))
    assert calibration.module_projection(f"{ENC}.k_proj", names) == f"{ENC}.k_proj"
    assert calibration.module_projection(f"{CROSS}.v_proj", names) == f"{CROSS}.v_proj"
    assert calibration.module_projection("lm_head", names) is None
    norm = "model.encoder.layers.0.pre_self_attn_layernorm"
    assert calibration.module_projection(norm, names) is None
    assert calibration.module_projection("model.decoder.layers.99.mlp.up_proj", names) is None
    down = "model.encoder.layers.{}.mlp.down_proj"
    scales = {down.format(i): 1.0 for i in range(9)}
    scales |= {down.format(9): 30.0, "model.decoder.layers.0.mlp.down_proj": 30.0}
    kept, excluded = calibration.split_outlier_scales(scales)
    assert excluded == [down.format(9)] and len(kept) == 10
