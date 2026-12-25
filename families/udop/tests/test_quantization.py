# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import numpy as np
import pytest

from families.udop import calibrate_fp8_scales as calibration
from families.udop import quantization as q
from families.udop.model import build

CONFIG = {"d_model": 1024, "num_layers": 24, "d_ff": 4096, "vocab_size": 33201}


def _table(layers):
    return dict.fromkeys(q.projections(layers), 0.5)


def test_projection_groups_cover_every_mlp_projection_once():
    names = q.projections(24)
    assert len(names) == len(set(names)) == 2 * 24 * 2
    assert all(".DenseReluDense.w" in name for name in names)
    assert ("encoder.block.3.layer.1.DenseReluDense.wi",) in q.gemms(24)
    assert ("decoder.block.23.layer.2.DenseReluDense.wo",) in q.gemms(24)


def test_committed_scales_cover_the_large_config():
    table = q.load_activation_scales(CONFIG)
    assert sorted(table) == sorted(q.projections(24))
    scales = q.gemm_input_scales(24, table)
    assert all(np.isfinite(value) and value > 0 for value in scales.values())


def test_unknown_config_asks_for_calibration():
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        q.load_activation_scales(dict(CONFIG, d_model=768))


def test_input_scales_keep_values_and_skip_null_entries():
    table = _table(1)
    table["encoder.block.0.layer.1.DenseReluDense.wo"] = 2.0
    table["decoder.block.0.layer.2.DenseReluDense.wi"] = None
    scales = q.gemm_input_scales(1, table)
    assert scales["encoder.block.0.layer.1.DenseReluDense.wo"] == 2.0
    assert "decoder.block.0.layer.2.DenseReluDense.wi" not in scales
    assert scales["encoder.block.0.layer.1.DenseReluDense.wi"] == 0.5


@pytest.mark.parametrize("value", [0.0, -1.0, float("nan"), True, "1"])
def test_input_scales_reject_invalid_values(value):
    table = _table(1)
    table[q.projections(1)[0]] = value
    with pytest.raises(ValueError, match="finite and positive"):
        q.gemm_input_scales(1, table)


def test_missing_scale_is_an_error():
    table = _table(1)
    del table[q.projections(1)[0]]
    with pytest.raises(ValueError, match="no entry"):
        q.gemm_input_scales(1, table)


def test_weight_quantization_uses_one_scale_per_row():
    import ml_dtypes

    weight = np.array([[1.0, -448.0, 3.0], [0.0, 0.0, 0.0], [0.5, 0.25, -0.125]], np.float32)
    packed, scale = q.quantize_fp8_weight(weight)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    np.testing.assert_allclose(scale, [1.0, q.WEIGHT_SCALE_FLOOR, 0.5 / 448], rtol=1e-6)
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale[:, None]
    np.testing.assert_allclose(restored, weight, rtol=0.07, atol=1e-6)
    with pytest.raises(ValueError, match="non-finite"):
        q.quantize_fp8_weight(np.array([[np.inf]], np.float32))


def test_quantized_checkpoints_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="already quantized"):
        q.reject_quantized_checkpoint(
            tmp_path, {}, ["encoder.block.0.layer.1.DenseReluDense.wi.input_scale"]
        )
    with pytest.raises(ValueError, match="already quantized"):
        q.reject_quantized_checkpoint(
            tmp_path, {"quantization_config": {"quant_method": "fp8"}}, []
        )
    q.reject_quantized_checkpoint(
        tmp_path, {}, ["encoder.block.0.layer.1.DenseReluDense.wi.weight"]
    )


def test_fp8_needs_the_bf16_build():
    request = SimpleNamespace(
        task="images_text_to_text",
        backend="trt",
        precision="fp32",
        max_batch_size=1,
        tensor_parallel_size=1,
        context_parallel_size=1,
        dynamic_kv_cache=False,
        quantization="fp8",
        fp32_layers=(),
        video_num_frames=None,
        mtp_seq_len=None,
    )
    with pytest.raises(NotImplementedError, match="bf16"):
        build(request, None)
    with pytest.raises(ValueError, match="other than FP8"):
        build(SimpleNamespace(**dict(vars(request), precision="bf16", quantization="nvfp4")), None)


def test_calibration_kinds_and_outliers():
    assert calibration._kind("decoder.block.7.layer.2.DenseReluDense.wo") == (
        "decoder.layer.2.DenseReluDense.wo"
    )
    scales = {f"encoder.block.{i}.layer.1.DenseReluDense.wo": 1.0 for i in range(5)}
    scales["encoder.block.2.layer.1.DenseReluDense.wo"] = 30.0
    kept, excluded = calibration.split_outlier_scales(scales)
    assert excluded == ["encoder.block.2.layer.1.DenseReluDense.wo"] and len(kept) == 4


def test_calibration_cli_requires_a_model_dir():
    with pytest.raises(SystemExit):
        calibration.main([])
