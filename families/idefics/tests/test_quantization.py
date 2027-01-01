# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MXFP8 weight format, recipe and build options of the IDEFICS language model."""

from types import SimpleNamespace

import ml_dtypes
import numpy as np
import pytest

from families.idefics.quantization import (
    FP8_E4M3_MAX,
    PROJECTIONS,
    QuantContext,
    is_projection,
    language_quantization,
    quantize_mxfp8_weight,
)


def _dequantize(codes, scales):
    values = codes.view(ml_dtypes.float8_e4m3fn).astype(np.float32)
    factor = np.exp2(scales.astype(np.float32) - 127)
    return (values.reshape(*scales.shape, 32) * factor[..., None]).reshape(codes.shape)


def test_weight_round_trip_and_minimal_power_of_two_scale():
    rng = np.random.default_rng(0)
    weight = rng.standard_normal((8, 96)).astype(np.float32) * np.exp2(rng.integers(-12, 4, (8, 1)))
    weight[3, 40] = 77.0
    codes, scales = quantize_mxfp8_weight(weight)
    assert codes.shape == (8, 96) and codes.dtype == np.uint8
    assert scales.shape == (8, 3) and scales.dtype == np.uint8
    restored = _dequantize(codes, scales)
    # E4M3 keeps 3 mantissa bits: a normal value is within half a step (2**-4 relative).
    block_amax = np.abs(weight).reshape(8, 3, 32).max(-1)
    floor = np.repeat(block_amax * 2.0**-9, 32, axis=1)
    assert np.all(np.abs(restored - weight) <= np.abs(weight) * 2.0**-4 + floor)
    ratio = block_amax / FP8_E4M3_MAX
    scale = np.exp2(scales.astype(np.float64) - 127)
    assert np.all(scale >= ratio) and np.all(scale / 2 < ratio)


def test_zero_block_gets_unit_scale_and_zero_codes():
    weight = np.zeros((2, 64), dtype=np.float32)
    weight[1, 32:] = 1.0
    codes, scales = quantize_mxfp8_weight(weight)
    assert scales[0].tolist() == [127, 127] and scales[1, 0] == 127
    assert not codes[0].any() and not codes[1, :32].any()
    np.testing.assert_array_equal(_dequantize(codes, scales), weight)


@pytest.mark.parametrize(
    "weight", [np.ones((4, 48), np.float32), np.ones(64, np.float32), np.full((2, 32), np.inf)]
)
def test_unsupported_weights_are_rejected(weight):
    with pytest.raises(ValueError):
        quantize_mxfp8_weight(weight)


def test_recipe_covers_the_language_projections_only():
    for stem in PROJECTIONS:
        layer = "gated_cross_attn_layers" if stem.startswith("cross_attn") else "layers"
        assert is_projection(f"model.{layer}.7.{stem}")
    for name in (
        "lm_head",
        "lm_head.additional_fc",
        "model.layers.0.self_attn.q_proj.weight",
        "model.gated_cross_attn_layers.0.cross_attn.q_layer_norm",
        "model.vision_model.encoder.layers.0.self_attn.q_proj",
        "model.vision_model.encoder.layers.0.mlp.fc1",
        "model.perceiver_resampler.blocks.0.0.q_proj",
    ):
        assert not is_projection(name)
    context = QuantContext(frozenset({"mlp.down_proj"}))
    assert context.quantized("model.layers.2.mlp.down_proj")
    assert not context.quantized("model.layers.2.mlp.up_proj")


def _request(**changes):
    values = dict(
        dynamic_kv_cache=False,
        max_prefill_tokens=None,
        task="images_text_to_text",
        backend="trt",
        precision="bf16",
        max_batch_size=1,
        tensor_parallel_size=1,
        context_parallel_size=1,
        quantization="nvfp4",
        fp32_layers=None,
        image_width=None,
        image_height=None,
        video_num_frames=None,
        mtp_seq_len=None,
        model_dir="/nonexistent",
    )
    values.update(changes)
    return SimpleNamespace(**values)


@pytest.mark.parametrize("quantization", ["nvfp4", "fp8", "int8"])
def test_other_quantizations_are_refused(quantization):
    from families.idefics.model import build

    with pytest.raises(ValueError, match="none or mxfp8"):
        build(_request(quantization=quantization), writer=None)
    with pytest.raises(ValueError, match="none or mxfp8"):
        language_quantization(quantization)


def test_quantized_build_keeps_detailed_layer_names():
    import tensorrt as trt

    options = SimpleNamespace(profiling_verbosity=None)
    language_quantization("mxfp8").configure(options)
    assert options.profiling_verbosity == trt.ProfilingVerbosity.DETAILED


@pytest.mark.gpu
@pytest.mark.trt
def test_tiny_mxfp8_projection_matches_bf16_and_keeps_zero_blocks_finite():
    import tensorrt as trt
    import torch

    from families.idefics.graph import BF16, Graph

    rng = np.random.default_rng(1)
    x = rng.standard_normal((5, 64)).astype(np.float32)
    x[0] = 0.0
    x[2, :32] = 0.0
    weight = (rng.standard_normal((96, 64)) * 0.05).astype(BF16)
    names = ("model.layers.0.mlp.up_proj", "lm_head")
    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    graph = Graph(network, lambda name: weight, language_quantization("mxfp8"))
    rows = network.add_input("x", trt.bfloat16, x.shape)
    for name in names:
        graph.output(graph.cast(graph.linear(rows, name), trt.float32), name)
    plan = builder.build_serialized_network(network, builder.create_builder_config())
    assert plan is not None
    engine = trt.Runtime(logger).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    source = torch.as_tensor(x, dtype=torch.bfloat16, device="cuda")
    outputs = {name: torch.empty((5, 96), dtype=torch.float32, device="cuda") for name in names}
    assert context.set_tensor_address("x", source.data_ptr())
    for name, output in outputs.items():
        assert context.set_tensor_address(name, output.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    expected = source.float().cpu().numpy() @ weight.astype(np.float32).T
    quantized = outputs[names[0]].cpu().numpy()
    assert np.isfinite(quantized).all()
    # An all-zero row stays (almost) zero: only the 2**-100 offset reaches the GEMM.
    assert np.abs(quantized[0]).max() < 1e-20
    error = np.linalg.norm(quantized - expected) / np.linalg.norm(expected)
    assert error < 0.06
    unquantized = outputs[names[1]].cpu().numpy()
    assert np.linalg.norm(unquantized - expected) / np.linalg.norm(expected) < 0.01
    assert error > np.linalg.norm(unquantized - expected) / np.linalg.norm(expected)
