# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sapiens2 FP8 self-quantization: recipe, scale file, refusals, tiny engine."""

import json
from pathlib import Path

import numpy as np
import pytest
from tensorrt_model_connect import BuildRequest

from families.sapiens2 import calibrate_fp8_scales as calibration
from families.sapiens2 import quantization as Q
from tools.variant_coverage import covers_variant

ml_dtypes = pytest.importorskip("ml_dtypes")

KEY_1B = "sapiens2-h1536-l40-i6144-a24"
CONFIG_1B = {
    "hidden_size": 1536,
    "num_hidden_layers": 40,
    "intermediate_size": 6144,
    "num_attention_heads": 24,
}


def _table(layers, value=0.5, **overrides):
    table = {Q.projection_name(i, p): value for i in range(layers) for p in Q.PROJECTIONS}
    table.update(overrides)
    return table


def test_scale_key_of_the_pose_1b_checkpoint():
    assert Q.scale_key(CONFIG_1B) == KEY_1B


def test_committed_scale_file_covers_every_projection_of_the_pose_1b_model():
    table = json.loads((Path(Q.__file__).parent / Q.ACTIVATION_SCALES_FILENAME).read_text())
    assert set(table) == {KEY_1B}
    entries = table[KEY_1B]
    assert set(entries) == {Q.projection_name(i, p) for i in range(40) for p in Q.PROJECTIONS}
    assert all(value > 0 and np.isfinite(value) for value in entries.values() if value is not None)
    # The projections of one group read the same input, so the calibration gives them one scale.
    for i in range(40):
        for gemm in Q.GEMMS:
            assert len({entries[Q.projection_name(i, p)] for p in gemm}) == 1, (i, gemm)
    # fp16: the down projections of layers 31 and 39 see massive activations.
    nulls = {name for name, value in entries.items() if value is None}
    assert nulls == {"layers.31.mlp.down_proj", "layers.39.mlp.down_proj"}
    scales = Q.graph_input_scales(CONFIG_1B, entries)
    assert len(scales) == 40 * len(Q.PROJECTIONS) - 2
    assert "model.model.layer.31.mlp.down_proj" not in scales


def test_unknown_model_config_asks_for_calibration():
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        Q.load_activation_scales(CONFIG_1B | {"num_hidden_layers": 2})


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


def test_group_scales_use_the_largest_value_and_graph_names():
    table = _table(2, 0.25, **{"layers.1.attention.k_proj": 0.5})
    scales = Q.graph_input_scales({"num_hidden_layers": 2}, table)
    assert set(scales) == {Q.graph_name(i, p) for i in range(2) for p in Q.PROJECTIONS}
    for projection in ("q_proj", "k_proj", "v_proj"):
        assert scales[f"model.model.layer.1.attention.{projection}"] == 0.5
    assert scales["model.model.layer.1.attention.o_proj"] == 0.25


def test_null_scale_keeps_the_group_fp16():
    table = _table(2, **{"layers.1.mlp.up_proj": None, "layers.0.attention.o_proj": None})
    scales = Q.graph_input_scales({"num_hidden_layers": 2}, table)
    assert "model.model.layer.1.mlp.gate_proj" not in scales
    assert "model.model.layer.0.attention.o_proj" not in scales
    assert len(scales) == 2 * len(Q.PROJECTIONS) - 3


@pytest.mark.parametrize(
    "table",
    [
        _table(2, **{"layers.0.mlp.down_proj": 0.0}),
        _table(2, **{"layers.0.mlp.down_proj": float("inf")}),
        _table(2, **{"layers.0.mlp.down_proj": "0.5"}),
        _table(2, **{"layers.0.mlp.down_proj": True}),
        {k: v for k, v in _table(2).items() if k != "layers.1.attention.v_proj"},
    ],
)
def test_bad_or_missing_scales_are_refused(table):
    with pytest.raises(ValueError):
        Q.graph_input_scales({"num_hidden_layers": 2}, table)


def test_all_null_scales_are_refused():
    with pytest.raises(RuntimeError, match="matched no projection"):
        Q.graph_input_scales({"num_hidden_layers": 1}, _table(1, None))


@pytest.mark.parametrize(
    ("precision", "quantization", "error"),
    [("fp16", "nvfp4", NotImplementedError), ("fp32", "fp8", ValueError)],
)
def test_build_refuses_unsupported_quantization_requests(tmp_path, precision, quantization, error):
    from families.sapiens2.model import build

    request = BuildRequest(
        tmp_path,
        tmp_path / "test.bundle",
        "sapiens2",
        "keypoint_detection",
        precision,
        quantization=quantization,
    )
    with pytest.raises(error, match="quantization"):
        build(request, None)


def test_compile_engine_refuses_fp8_in_fp32():
    from families.sapiens2.model import compile_engine

    with pytest.raises(ValueError, match="requires precision fp16"):
        compile_engine({}, {}, precision="fp32", fp8={"model.model.layer.0.mlp.down_proj": 1.0})


def test_calibration_names_outliers_and_crops():
    assert (
        calibration.module_projection("model.model.layer.7.attention.k_proj")
        == "layers.7.attention.k_proj"
    )
    assert calibration.module_projection("model.model.layer.7.mlp.down_proj") == (
        "layers.7.mlp.down_proj"
    )
    assert calibration.module_projection("model.model.layer.7.attention.q_norm") is None
    assert calibration.module_projection("decode_head.conv_layers.0.convolution") is None
    kept, excluded = calibration.split_outlier_scales(
        {f"layers.{i}.mlp.down_proj": 1.0 for i in range(9)}
        | {"layers.9.mlp.down_proj": 30.0, "layers.0.mlp.up_proj": 30.0}
    )
    assert excluded == ["layers.9.mlp.down_proj"] and len(kept) == 10
    row = {
        "width": 640,
        "height": 480,
        "objects": {
            "bbox": [[10.4, 20.6, 110.0, 470.0], [0.0, 0.0, 600.0, 400.0], [300, 50, 600, 450]],
            "category": [0, 2, 0],
        },
    }
    assert calibration.person_box(row) == [300, 50, 300, 400]
    row["objects"]["category"] = [0, 2, 1]
    assert calibration.person_box(row) == [10, 20, 100, 449]
    row["objects"]["bbox"][0] = [10.0, 20.0, 60.0, 200.0]
    assert calibration.person_box(row) is None


def _tiny_heatmaps(fp8):
    import tensorrt as trt
    import torch
    from transformers import Sapiens2ForPoseEstimation

    from families.sapiens2.model import compile_engine
    from families.sapiens2.tests.math_check import tiny_config

    torch.manual_seed(381)
    config = tiny_config()
    model = Sapiens2ForPoseEstimation(config).eval()
    weights = {k: v.detach().numpy().copy() for k, v in model.state_dict().items()}
    torch.manual_seed(41)
    pixels = torch.randn(1, 3, 32, 24)
    amax = {}

    def record(name):
        def hook(_module, inputs, _output):
            amax[name] = float(inputs[0].abs().max())

        return hook

    for name, module in model.named_modules():
        if calibration.module_projection(name):
            module.register_forward_hook(record(name))
    with torch.no_grad():
        model(pixels)
    scales = {name: value / Q.FP8_E4M3_MAX for name, value in amax.items()} if fp8 else None
    plan = compile_engine(config.to_dict(), weights, precision="fp16", fp8=scales)
    engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    source = pixels.cuda()
    heatmaps = torch.empty(tuple(engine.get_tensor_shape("heatmaps")), device="cuda")
    context.set_tensor_address("pixel_values", source.data_ptr())
    context.set_tensor_address("heatmaps", heatmaps.data_ptr())
    stream = torch.cuda.current_stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    layers = engine.create_engine_inspector().get_engine_information(
        trt.LayerInformationFormat.JSON
    )
    return heatmaps.cpu().numpy(), layers, len(amax)


@pytest.mark.gpu
@pytest.mark.trt
@covers_variant(precision="fp16", quantization="fp8")
def test_tiny_fp8_engine_matches_fp16():
    fp16, _, _ = _tiny_heatmaps(False)
    fp8, layers, projections = _tiny_heatmaps(True)
    assert projections == 4 * len(Q.PROJECTIONS)
    assert np.isfinite(fp8).all()
    error = np.linalg.norm(fp8 - fp16) / np.linalg.norm(fp16)
    assert error < 0.1, error
    assert "FP8" in layers
