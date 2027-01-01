# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 and NVFP4 recipe, weight quantization, calibration hooks and tiny quantized GEMM engines."""

import json
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest

from families.skyreels_v2 import quantization as q
from families.skyreels_v2.checkpoint import BLOCKS
from families.skyreels_v2.profile import Profile


def _amax(value=10.0):
    return {f"blocks.{n}.{kind}": value for n in range(BLOCKS) for kind in q.GEMMS}


def test_weight_quantization_uses_one_scale_per_output_channel():
    rng = np.random.default_rng(0)
    weight = rng.standard_normal((32, 64)).astype(np.float32)
    weight[3] *= 100.0
    packed, scales = q.quantize_fp8_weight(weight)
    assert packed.dtype == np.uint8 and packed.shape == (32, 64)
    assert scales.dtype == np.float32 and scales.shape == (32,)
    np.testing.assert_allclose(scales, np.abs(weight).max(axis=1) / 448.0, rtol=1e-6)
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scales[:, None]
    # e4m3 keeps 3 mantissa bits: the relative rounding error is at most 1/16.
    assert np.all(np.abs(restored - weight) <= np.abs(weight) / 16 + scales[:, None] * 2.0**-9)
    np.testing.assert_allclose(np.abs(restored).max(axis=1), np.abs(weight).max(axis=1), rtol=1e-6)


@pytest.mark.parametrize(
    "weight",
    [np.zeros((4, 4)), np.array([[1.0, 2.0], [0.0, 0.0]]), np.full((4, 4), np.nan), np.ones(4)],
)
def test_weight_quantization_refuses_invalid_weights(weight):
    with pytest.raises(ValueError):
        q.quantize_fp8_weight(weight)


def test_gemm_kinds_cover_the_block_projections():
    assert q.gemm_kind("blocks.3.attn1.to_k") == (3, "qkv")
    assert q.gemm_kind("blocks.0.attn1.to_out.0") == (0, "o1")
    assert q.gemm_kind("blocks.39.attn2.to_q") == (39, "q2")
    assert q.gemm_kind("blocks.7.ffn.net.2") == (7, "fc2")
    # Cross-attention key and value read the 512 text rows and stay BF16.
    assert q.gemm_kind("blocks.1.attn2.to_k") is None
    assert q.gemm_kind("blocks.1.attn2.to_v") is None
    assert q.gemm_kind("proj_out") is None
    assert q.gemm_kind("condition_embedder.time_proj") is None


def test_recipe_quantizes_320_projections():
    context = q.build_quant_context(Path("unused"), BLOCKS, amax=_amax())
    assert len(context.input_scales) == BLOCKS * len(q.RECIPE)
    quantized = [
        f"blocks.{n}.{projection}"
        for n in range(BLOCKS)
        for kind in q.RECIPE
        for projection in q.GEMMS[kind]
        if context.quantized(f"blocks.{n}.{projection}")
    ]
    assert len(quantized) == 320
    assert context.input_scales["blocks.5.fc1"] == pytest.approx(10.0 / 448.0)
    assert not context.quantized("blocks.5.attn2.to_v")


def test_outlier_keeps_bf16_and_ffn_pairs_stay_together():
    amax = _amax()
    amax["blocks.4.fc2"] = 10.0 * q.OUTLIER_RATIO * 1.5
    amax["blocks.9.qkv"] = 10.0 * q.OUTLIER_RATIO * 1.5
    scales = q.input_scales_from_amax(amax, BLOCKS)
    assert "blocks.4.fc2" not in scales and "blocks.4.fc1" not in scales
    assert "blocks.9.qkv" not in scales and "blocks.9.o1" in scales
    assert "blocks.5.fc1" in scales


def test_missing_or_invalid_calibration_range_raises():
    amax = _amax()
    del amax["blocks.12.o2"]
    with pytest.raises(ValueError, match="blocks.12.o2"):
        q.input_scales_from_amax(amax, BLOCKS)
    amax = _amax()
    amax["blocks.0.q2"] = float("nan")
    with pytest.raises(ValueError, match="blocks.0.q2"):
        q.input_scales_from_amax(amax, BLOCKS)
    with pytest.raises(ValueError, match="unknown"):
        q.input_scales_from_amax(_amax(), BLOCKS, ("kv2",))


def test_calibration_inputs_are_not_test_inputs():
    Profile(*q.CALIBRATION_PROFILE)
    manifests = Path(__file__).with_name("manifests")
    test_prompts = {
        case["test_prompt"]
        for path in manifests.glob("*.json")
        for case in json.loads(path.read_text(encoding="utf-8"))["testcases"]
    }
    assert test_prompts and test_prompts.isdisjoint(q.CALIBRATION_PROMPTS)
    assert len(set(q.CALIBRATION_PROMPTS)) == len(q.CALIBRATION_PROMPTS)


def test_recorded_modules_exist_in_the_diffusers_transformer():
    from diffusers import SkyReelsV2Transformer3DModel

    model = SkyReelsV2Transformer3DModel(
        patch_size=(1, 2, 2),
        num_attention_heads=2,
        attention_head_dim=8,
        in_channels=4,
        out_channels=4,
        text_dim=16,
        freq_dim=16,
        ffn_dim=32,
        num_layers=2,
        cross_attn_norm=True,
        qk_norm="rms_norm_across_heads",
    )
    names = {name for name, _ in model.named_modules()}
    for block in range(2):
        for projections in q.GEMMS.values():
            for projection in projections:
                assert f"blocks.{block}.{projection}" in names


@pytest.mark.trt
def test_fp8_linear_engine_runs_an_fp8_gemm():
    import tensorrt as trt
    import torch

    from families.skyreels_v2.graph import Graph

    assert torch.cuda.is_available(), "SkyReels FP8 test requires CUDA"
    rng = np.random.default_rng(1)
    rows, inputs, outputs = 64, 128, 96
    x = rng.standard_normal((rows, inputs)).astype(np.float32)
    weight = (0.05 * rng.standard_normal((outputs, inputs))).astype(np.float32)
    bias = rng.standard_normal(outputs).astype(np.float32)

    def run(multiplier):
        graph = Graph(verbose=False)
        source = graph.net.add_input("input", trt.float32, (rows, inputs))
        context = q.QuantContext({"blocks.0.fc1": float(np.abs(x).max()) / 448.0 * multiplier})
        result = context.linear(graph, source, weight, bias, "blocks.0.ffn.net.0.proj")
        graph.mark(result, "output")
        plan = graph.serialize("FP8 test", 1, detailed=True)
        engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(plan)
        info = json.loads(
            engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON)
        )
        gemm_inputs = {
            item.get("Datatype")
            for layer in info["Layers"]
            if layer.get("LayerType") == "gemm"
            for item in layer.get("Inputs", [])
        }
        context_ = engine.create_execution_context()
        source_gpu = torch.from_numpy(x).cuda()
        output = torch.empty((rows, outputs), dtype=torch.float32, device="cuda")
        context_.set_tensor_address("input", source_gpu.data_ptr())
        context_.set_tensor_address("output", output.data_ptr())
        stream = torch.cuda.current_stream()
        assert context_.execute_async_v3(stream.cuda_stream)
        stream.synchronize()
        return output.cpu().numpy(), gemm_inputs

    expected = x @ weight.T + bias
    output, gemm_inputs = run(1.0)
    assert gemm_inputs == {"FP8"}
    error = np.linalg.norm(output - expected) / np.linalg.norm(expected)
    assert error < 0.05
    clipped, _ = run(0.1)
    assert np.linalg.norm(clipped - expected) / np.linalg.norm(expected) > 3 * error


def _decode_nvfp4(packed, block_scale, weight_scale_2):
    codes = np.stack([packed & 0xF, packed >> 4], axis=-1).reshape(packed.shape[0], -1)
    grid = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], np.float32)
    values = grid[codes & 7] * np.where(codes >= 8, -1.0, 1.0)
    scales = block_scale.view(ml_dtypes.float8_e4m3fn).astype(np.float32)
    return values * np.repeat(scales, q.NVFP4_BLOCK_SIZE, axis=1) * weight_scale_2


def test_nvfp4_weight_quantization_packs_e2m1_blocks():
    rng = np.random.default_rng(2)
    weight = rng.standard_normal((32, 64)).astype(np.float32)
    packed, block_scale, weight_scale_2 = q.quantize_nvfp4_weight(weight)
    assert packed.dtype == np.uint8 and packed.shape == (32, 32)
    assert block_scale.dtype == np.uint8 and block_scale.shape == (32, 4)
    assert weight_scale_2 == pytest.approx(np.abs(weight).max() / (6.0 * 448.0), rel=1e-6)
    restored = _decode_nvfp4(packed, block_scale, weight_scale_2)
    assert np.linalg.norm(restored - weight) / np.linalg.norm(weight) < 0.12
    # Values on the E2M1 grid of a block scaled to 6 come back exactly; 0.25 and 2.5 tie to even.
    exact = np.array([[6, 4, 3, 2, 1.5, 1, 0.5, 0, -6, -4, -3, -2, -1.5, -1, -0.5, 0]], np.float32)
    packed, block_scale, weight_scale_2 = q.quantize_nvfp4_weight(exact)
    np.testing.assert_allclose(_decode_nvfp4(packed, block_scale, weight_scale_2), exact, rtol=1e-6)
    ties = np.array([[6, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5] + [0] * 8], np.float32)
    packed, block_scale, weight_scale_2 = q.quantize_nvfp4_weight(ties)
    np.testing.assert_allclose(
        _decode_nvfp4(packed, block_scale, weight_scale_2)[0, :8], [6, 0, 1, 1, 2, 2, 4, 4]
    )


@pytest.mark.parametrize(
    "weight", [np.zeros((2, 16)), np.ones((2, 24)), np.array([[np.inf] + [1.0] * 15])]
)
def test_nvfp4_weight_quantization_refuses_invalid_weights(weight):
    with pytest.raises(ValueError, match="NVFP4"):
        q.quantize_nvfp4_weight(weight)


def test_nvfp4_recipe_builds_the_feed_forward_as_nvfp4():
    context = q.build_quant_context(Path("unused"), BLOCKS, amax=_amax(), nvfp4=q.NVFP4_RECIPE)
    assert context.nvfp4 == {"fc1", "fc2"}
    assert len(context.input_scales) == BLOCKS * len(q.RECIPE)
    with pytest.raises(ValueError, match="not in the recipe"):
        q.build_quant_context(Path("unused"), BLOCKS, amax=_amax(), recipe=("fc1",), nvfp4=("fc2",))


@pytest.mark.trt
def test_nvfp4_linear_engine_runs_an_fp4_gemm():
    import tensorrt as trt
    import torch

    from families.skyreels_v2.graph import Graph

    assert torch.cuda.is_available(), "SkyReels NVFP4 test requires CUDA"
    rng = np.random.default_rng(3)
    rows, inputs, outputs = 64, 128, 96
    x = rng.standard_normal((rows, inputs)).astype(np.float32)
    weight = (0.05 * rng.standard_normal((outputs, inputs))).astype(np.float32)
    bias = rng.standard_normal(outputs).astype(np.float32)

    def run(multiplier):
        graph = Graph(verbose=False)
        source = graph.net.add_input("input", trt.float32, (rows, inputs))
        scale = float(np.abs(x).max()) / 448.0 * multiplier
        context = q.QuantContext({"blocks.0.fc1": scale}, nvfp4=frozenset({"fc1"}))
        result = context.linear(graph, source, weight, bias, "blocks.0.ffn.net.0.proj")
        graph.mark(result, "output")
        plan = graph.serialize("NVFP4 test", 1, detailed=True)
        engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(plan)
        info = json.loads(
            engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON)
        )
        gemm_inputs = {
            item.get("Datatype")
            for layer in info["Layers"]
            if layer.get("LayerType") == "gemm"
            for item in layer.get("Inputs", [])
        }
        context_ = engine.create_execution_context()
        source_gpu = torch.from_numpy(x).cuda()
        output = torch.empty((rows, outputs), dtype=torch.float32, device="cuda")
        context_.set_tensor_address("input", source_gpu.data_ptr())
        context_.set_tensor_address("output", output.data_ptr())
        stream = torch.cuda.current_stream()
        assert context_.execute_async_v3(stream.cuda_stream)
        stream.synchronize()
        return output.cpu().numpy(), gemm_inputs

    expected = x @ weight.T + bias
    output, gemm_inputs = run(1.0)
    assert "FP4E2M1" in gemm_inputs
    assert np.isfinite(output).all()
    error = np.linalg.norm(output - expected) / np.linalg.norm(expected)
    assert error < 0.2
    clipped, _ = run(0.01)
    assert np.linalg.norm(clipped - expected) / np.linalg.norm(expected) > 2 * error
