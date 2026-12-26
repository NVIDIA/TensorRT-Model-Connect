# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from types import SimpleNamespace

import numpy as np
import pytest

from families.t5gemma2 import calibrate_fp8_scales as calibration
from families.t5gemma2 import quantization as q
from families.t5gemma2.model import build

STACK = {"hidden_size": 1152, "num_hidden_layers": 26, "intermediate_size": 6912}
ENCODER, DECODER = dict(STACK), dict(STACK, vocab_size=262144)


def test_projection_groups_cover_every_mlp_projection_once():
    names = q.projections(26, 26)
    assert len(names) == len(set(names)) == 2 * 26 * 3
    assert all(".mlp." in name for name in names)
    assert (
        "model.decoder.layers.3.mlp.gate_proj",
        "model.decoder.layers.3.mlp.up_proj",
    ) in q.gemms(26, 26)
    assert ("model.encoder.layers.25.mlp.down_proj",) in q.gemms(26, 26)


def test_committed_scales_cover_the_1b_config():
    table = q.load_activation_scales(ENCODER, DECODER)
    assert sorted(table) == sorted(q.projections(26, 26))
    scales = q.gemm_input_scales(26, 26, table)
    assert all(np.isfinite(value) and value > 0 for value in scales.values())


def test_unknown_config_asks_for_calibration():
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        q.load_activation_scales(dict(ENCODER, hidden_size=640), DECODER)


def test_input_scales_share_the_group_maximum_and_skip_null_groups():
    table = dict.fromkeys(q.projections(1, 1), 0.5)
    table["model.encoder.layers.0.mlp.up_proj"] = 2.0
    table["model.decoder.layers.0.mlp.down_proj"] = None
    scales = q.gemm_input_scales(1, 1, table)
    assert {scales[f"model.encoder.layers.0.mlp.{r}_proj"] for r in ("gate", "up")} == {2.0}
    assert "model.decoder.layers.0.mlp.down_proj" not in scales
    assert scales["model.decoder.layers.0.mlp.up_proj"] == 0.5


@pytest.mark.parametrize("value", [0.0, -1.0, float("nan"), True, "1"])
def test_input_scales_reject_invalid_values(value):
    table = dict.fromkeys(q.projections(1, 1), 0.5)
    table["model.decoder.layers.0.mlp.down_proj"] = value
    with pytest.raises(ValueError, match="finite and positive"):
        q.gemm_input_scales(1, 1, table)


def test_missing_scale_is_an_error():
    table = dict.fromkeys(q.projections(1, 1), 0.5)
    del table["model.encoder.layers.0.mlp.gate_proj"]
    with pytest.raises(ValueError, match="no entry"):
        q.gemm_input_scales(1, 1, table)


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
            tmp_path, {}, ["model.decoder.layers.0.mlp.up_proj.input_scale"]
        )
    with pytest.raises(ValueError, match="already quantized"):
        q.reject_quantized_checkpoint(
            tmp_path, {"quantization_config": {"quant_method": "fp8"}}, []
        )
    q.reject_quantized_checkpoint(tmp_path, {}, ["model.decoder.layers.0.mlp.up_proj.weight"])


def test_fp8_needs_the_bf16_build():
    request = SimpleNamespace(
        dynamic_kv_cache=False,
        backend="trt",
        task="text_continuation",
        precision="fp32",
        tensor_parallel_size=1,
        context_parallel_size=1,
        max_batch_size=1,
        quantization="fp8",
        fp32_layers=(),
        image_height=None,
        image_width=None,
        video_num_frames=None,
        mtp_seq_len=None,
    )
    with pytest.raises(NotImplementedError, match="bf16"):
        build(request, None)


def test_calibration_names_and_outliers():
    name = "model.encoder.text_model.layers.4.mlp.gate_proj"
    assert calibration.module_projection(name) == "model.encoder.layers.4.mlp.gate_proj"
    assert calibration.module_projection("model.decoder.layers.0.mlp.down_proj") == (
        "model.decoder.layers.0.mlp.down_proj"
    )
    assert calibration.module_projection("model.decoder.layers.0.self_attn.k_proj") is None
    assert calibration.module_projection("model.encoder.vision_tower.x.mlp.fc1_proj") is None
    assert calibration._kind("model.decoder.layers.0.mlp.down_proj") == "decoder.mlp.down_proj"
    scales = {f"model.encoder.layers.{i}.mlp.down_proj": 1.0 for i in range(5)}
    scales["model.encoder.layers.2.mlp.down_proj"] = 30.0
    kept, excluded = calibration.split_outlier_scales(scales)
    assert excluded == ["model.encoder.layers.2.mlp.down_proj"] and len(kept) == 4


def test_calibration_cli_requires_a_model_dir():
    with pytest.raises(SystemExit):
        calibration.main([])
    assert json.loads(json.dumps(calibration.SOURCES)) == [[32, 64], [16, 512]]
