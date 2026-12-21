# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPTBigCode FP8 self-quantization: recipe, scale file and refusals."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ml_dtypes = pytest.importorskip("ml_dtypes")

from families.gpt_bigcode import calibrate_fp8_scales as calibration  # noqa: E402
from families.gpt_bigcode import quantization as Q  # noqa: E402

KEY = "gpt_bigcode-h768-l20-v49152"
CONFIG = SimpleNamespace(n_embd=768, n_layer=20, vocab_size=49152, n_positions=8192)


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
    assert set(entries) == {Q.projection_name(i, p) for i in range(20) for p in Q.PROJECTIONS}
    assert all(isinstance(v, float) and 0 < v < 1 for v in entries.values())
    assert len(Q.gemm_input_scales(CONFIG, entries)) == 20 * len(Q.PROJECTIONS)
    # The fused query/key/value projection is not part of the recipe.
    assert not any("c_attn" in name for name in entries)


def test_unknown_model_config_asks_for_calibration():
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        Q.load_activation_scales(SimpleNamespace(n_embd=64, n_layer=2, vocab_size=96))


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


TWO_LAYERS = SimpleNamespace(n_layer=2)


def test_gemm_scales_by_projection():
    table = _table(2, 0.25, **{"h.1.mlp.c_fc": 0.5})
    scales = Q.gemm_input_scales(TWO_LAYERS, table)
    assert set(scales) == set(table)
    assert scales["h.1.mlp.c_fc"] == 0.5 and scales["h.1.mlp.c_proj"] == 0.25


def test_null_scale_keeps_the_gemm_fp16():
    table = _table(2, **{"h.1.mlp.c_fc": None, "h.0.mlp.c_proj": None})
    scales = Q.gemm_input_scales(TWO_LAYERS, table)
    assert "h.1.mlp.c_fc" not in scales and "h.0.mlp.c_proj" not in scales
    assert len(scales) == 2 * len(Q.PROJECTIONS) - 2


@pytest.mark.parametrize(
    "table",
    [
        _table(2, **{"h.0.mlp.c_proj": 0.0}),
        _table(2, **{"h.0.mlp.c_proj": float("nan")}),
        _table(2, **{"h.0.mlp.c_proj": "0.5"}),
        _table(2, **{"h.0.mlp.c_proj": True}),
        {k: v for k, v in _table(2).items() if k != "h.1.mlp.c_fc"},
    ],
)
def test_bad_or_missing_scales_are_refused(table):
    with pytest.raises(ValueError):
        Q.gemm_input_scales(TWO_LAYERS, table)


def test_all_null_scales_are_refused():
    with pytest.raises(RuntimeError, match="matched no projection"):
        Q.gemm_input_scales(SimpleNamespace(n_layer=1), _table(1, None))


def test_quantized_checkpoint_is_refused(tmp_path):
    from safetensors.numpy import save_file

    Q.reject_quantized_checkpoint({}, tmp_path)  # no file: the loader names it
    save_file({"h.0.mlp.c_fc.weight": np.zeros((2, 2), np.float32)}, tmp_path / "model.safetensors")
    Q.reject_quantized_checkpoint({}, tmp_path)
    with pytest.raises(ValueError, match="already quantized"):
        Q.reject_quantized_checkpoint({"quantization_config": {"quant_algo": "FP8"}}, tmp_path)
    (tmp_path / "hf_quant_config.json").write_text("{}")
    with pytest.raises(ValueError, match="already quantized"):
        Q.reject_quantized_checkpoint({}, tmp_path)
    (tmp_path / "hf_quant_config.json").unlink()
    save_file(
        {
            "h.0.mlp.c_fc.weight": np.zeros((2, 2), np.float32),
            "h.0.mlp.c_fc.weight_scale": np.ones(1, np.float32),
        },
        tmp_path / "model.safetensors",
    )
    with pytest.raises(ValueError, match="already quantized"):
        Q.reject_quantized_checkpoint({}, tmp_path)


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

    from families.gpt_bigcode.model import build

    values = dict(
        model_dir=tmp_path,
        output_path=tmp_path / "out.bundle",
        family="gpt_bigcode",
        precision="fp16",
        task="text_continuation",
        quantization="fp8",
    )
    values.update(update)
    with pytest.raises(error, match="quantization"):
        build(BuildRequest(**values), None)


def test_build_engine_refuses_fp8_in_fp32():
    pytest.importorskip("tensorrt")
    from families.gpt_bigcode.graph import build_engine

    with pytest.raises(ValueError, match="requires precision fp16"):
        build_engine(
            CONFIG,
            None,
            max_cache_length=8,
            verbose=False,
            precision="fp32",
            fp8_scales={"h.0.mlp.c_fc": 1.0},
        )


def test_calibration_names_and_outliers():
    assert calibration.module_projection("transformer.h.7.mlp.c_fc") == "h.7.mlp.c_fc"
    assert calibration.module_projection("transformer.h.7.attn.c_proj") == "h.7.attn.c_proj"
    assert calibration.module_projection("transformer.h.7.mlp.c_proj") == "h.7.mlp.c_proj"
    assert calibration.module_projection("transformer.h.7.ln_1") is None
    assert calibration.module_projection("lm_head") is None
    kept, excluded = calibration.split_outlier_scales(
        {f"h.{i}.mlp.c_proj": 1.0 for i in range(9)}
        | {"h.9.mlp.c_proj": 30.0, "h.0.mlp.c_fc": 30.0}
    )
    assert excluded == ["h.9.mlp.c_proj"] and len(kept) == 10
