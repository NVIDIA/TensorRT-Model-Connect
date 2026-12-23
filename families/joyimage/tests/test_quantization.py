# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import numpy as np
import pytest

from families.joyimage import quantization as q
from families.joyimage.dit import DenoiserConfig


_BASE = DenoiserConfig(
    channels=16,
    hidden=4096,
    heads=32,
    text_dim=4096,
    mlp_dim=16384,
    layers=40,
    rotary_dims=(16, 56, 56),
    theta=10000.0,
)


def test_weight_scale_is_amax_over_448_and_round_trip_is_bounded():
    rng = np.random.default_rng(0)
    weight = rng.standard_normal((48, 64)).astype(np.float32)
    weight[3, 5] = -9.0
    quantized, scale = q.quantize_fp8_weight(weight)
    assert quantized.dtype.name == "float8_e4m3fn"
    assert quantized.shape == weight.shape
    assert scale == pytest.approx(9.0 / 448.0)
    restored = quantized.astype(np.float32) * scale
    assert restored[3, 5] == pytest.approx(-9.0)
    # e4m3 keeps 3 mantissa bits: a relative error of at most 2^-4 above the subnormals.
    large = np.abs(weight) > 2.0**-6 * 448 * scale
    assert np.all(np.abs(restored - weight)[large] <= np.abs(weight)[large] * 2.0**-4)


def test_all_zero_weight_is_rejected():
    with pytest.raises(ValueError, match="positive finite"):
        q.quantize_fp8_weight(np.zeros((4, 4), dtype=np.float32))


def test_committed_scales_cover_every_fp8_projection_of_the_base_model():
    scales = q.load_activation_scales(_BASE)
    assert len(scales) == _BASE.layers * len(q.FP8_PROJECTIONS)
    assert all(np.isfinite(value) and value > 0 for value in scales.values())


def test_unknown_model_config_asks_for_calibration():
    other = DenoiserConfig(16, 1024, 8, 1024, 4096, 2, (16, 56, 56), 10000.0)
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales.py"):
        q.load_activation_scales(other)


def test_missing_scale_is_rejected(tmp_path):
    table = json.loads(
        (Path(q.__file__).with_name(q.ACTIVATION_SCALES_FILENAME)).read_text(encoding="utf-8")
    )
    entries = table[q.scale_key(_BASE)]
    entries.pop(q.projection_names(_BASE.layers, q.FP8_PROJECTIONS)[-1])
    path = tmp_path / "scales.json"
    path.write_text(json.dumps(table), encoding="utf-8")
    with pytest.raises(ValueError, match="missing or invalid"):
        q.load_activation_scales(_BASE, path)


def test_calibration_tool_records_every_projection():
    from families.joyimage import calibrate_fp8_scales as calibration

    assert len(calibration.CALIBRATION_EDITS) == 16
    names = q.projection_names(2)
    assert names[0] == "double_blocks.0.attn.img_attn_qkv"
    assert len(names) == 2 * len(q.PROJECTIONS)
    assert set(q.FP8_PROJECTIONS) <= set(q.PROJECTIONS)


@pytest.mark.parametrize("quantization", ["nvfp4", "int8"])
def test_build_rejects_unsupported_quantization(tmp_path, quantization):
    from tensorrt_model_connect.build import BuildRequest

    from families.joyimage.model import build

    request = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "out.bundle",
        family="joyimage",
        task="images_text_to_image_edit",
        precision="bf16",
        tensor_parallel_size=1,
        quantization=quantization,
    )
    with pytest.raises(ValueError, match="quantization must be none or fp8"):
        build(request, None)


@pytest.mark.trt
@pytest.mark.gpu
def test_fp8_linear_builds_an_fp8_gemm_close_to_the_bf16_result():
    import tensorrt as trt
    import torch

    from families.joyimage import trt_ops as ops

    rng = np.random.default_rng(1)
    x = rng.standard_normal((1, 64, 128)).astype(np.float32)
    weight = (rng.standard_normal((96, 128)) * 0.05).astype(np.float32)
    bias = rng.standard_normal(96).astype(np.float32)
    graph = ops.create_graph(verbose=False, workspace_bytes=256 << 20, optimization_level=3)
    graph.config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    tensor = graph.network.add_input("x", ops.FP32, x.shape)
    result = ops.linear_fp8(graph, tensor, weight, bias, float(np.abs(x).max()) / 448.0)
    result = ops.cast(graph, result, ops.FP32)
    result.name = "y"
    graph.network.mark_output(result)
    plan = ops.serialize(graph, "FP8 linear")
    engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(plan)
    inspector = engine.create_engine_inspector()
    text = inspector.get_engine_information(trt.LayerInformationFormat.JSON).lower()
    assert "fp8" in text or "e4m3" in text
    context = engine.create_execution_context()
    source = torch.from_numpy(x).cuda()
    output = torch.empty((1, 64, 96), dtype=torch.float32, device="cuda")
    assert context.set_tensor_address("x", source.data_ptr())
    assert context.set_tensor_address("y", output.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    actual = output.cpu().numpy()
    expected = x @ weight.T + bias
    assert np.all(np.isfinite(actual))
    cosine = float(np.sum(actual * expected) / (np.linalg.norm(actual) * np.linalg.norm(expected)))
    assert cosine > 0.999
    assert np.max(np.abs(actual - expected)) < 0.1 * np.max(np.abs(expected))
