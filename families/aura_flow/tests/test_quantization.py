# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the AuraFlow denoiser."""

import json
from types import SimpleNamespace

import ml_dtypes
import numpy as np
import pytest

from families.aura_flow import calibrate_fp8_scales, quantization
from families.aura_flow.model import build

CONFIG = {
    "attention_head_dim": 256,
    "num_attention_heads": 12,
    "num_mmdit_layers": 4,
    "num_single_dit_layers": 32,
}


def test_every_projection_of_the_checkpoint_config_has_a_scale():
    scales = quantization.recipe(CONFIG)
    names = quantization.projection_names(4, 32)
    expected = 4 * len(quantization.JOINT_PROJECTIONS) + 32 * len(quantization.SINGLE_PROJECTIONS)
    assert len(names) == len(set(names)) == expected
    assert sorted(scales) == sorted(names)
    assert all(np.isfinite(value) and value > 0 for value in scales.values())
    assert all(quantization.bf16_scale(value) == value for value in scales.values())
    assert quantization.scale_key(CONFIG) == "aura_flow-h3072-j4-s32"


def test_unquantized_projections_are_not_in_the_recipe():
    names = set(quantization.projection_names(4, 32))
    for kept in (
        "pos_embed.proj",
        "context_embedder",
        "proj_out",
        "norm_out.linear",
        "time_step_proj.linear_1",
        "joint_transformer_blocks.0.norm1.linear",
        "joint_transformer_blocks.0.attn.to_out.0",
        "joint_transformer_blocks.0.ff.out_projection",
        "joint_transformer_blocks.0.ff_context.out_projection",
        "joint_transformer_blocks.0.attn.to_add_out",
        "single_transformer_blocks.0.attn.to_out.0",
        "single_transformer_blocks.0.norm1.linear",
    ):
        assert kept not in names


def test_calibration_covers_the_recipe():
    names = quantization.calibration_names(4, 32)
    assert len(names) == len(set(names))
    assert set(quantization.projection_names(4, 32)) <= set(names)
    table = quantization.load_activation_scales(quantization.scale_key(CONFIG))
    assert set(names) <= set(table)


def test_unknown_model_config_asks_for_calibration():
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales.py"):
        quantization.recipe({**CONFIG, "num_single_dit_layers": 31})


def test_missing_or_invalid_scale_is_refused(tmp_path):
    names = quantization.projection_names(4, 32)
    path = tmp_path / "scales.json"
    path.write_text(json.dumps({quantization.scale_key(CONFIG): dict.fromkeys(names[1:], 0.01)}))
    with pytest.raises(ValueError, match="missing for 1 projections"):
        quantization.recipe(CONFIG, path)
    path.write_text(
        json.dumps({quantization.scale_key(CONFIG): {**dict.fromkeys(names, 0.01), names[0]: 0.0}})
    )
    with pytest.raises(ValueError, match="finite and positive"):
        quantization.recipe(CONFIG, path)


def test_weight_quantization_scale_and_round_trip():
    rng = np.random.default_rng(3)
    weight = rng.standard_normal((32, 48)).astype(np.float32)
    quantized, scale = quantization.quantize_fp8_weight(weight)
    assert quantized.dtype == ml_dtypes.float8_e4m3fn
    assert scale == quantization.bf16_scale(np.abs(weight).max() / 448)
    restored = quantized.astype(np.float32) * scale
    # e4m3 keeps three mantissa bits: relative error at most 2^-4 above the subnormal range.
    assert np.all(
        np.abs(restored - weight) <= np.maximum(np.abs(weight) / 16, scale * 2.0**-9) + 1e-7
    )
    with pytest.raises(ValueError, match="no finite positive amax"):
        quantization.quantize_fp8_weight(np.zeros((4, 4), dtype=np.float32))


def _request(**overrides):
    values = {
        "task": "text_to_image",
        "backend": "trt",
        "precision": "bf16",
        "max_batch_size": 1,
        "tensor_parallel_size": 1,
        "context_parallel_size": 1,
        "fp32_layers": None,
        "video_num_frames": None,
        "mtp_seq_len": None,
        "quantization": "fp8",
        "dynamic_kv_cache": False,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_build_refuses_other_quantization_formats_and_fp32():
    for method in ("int8", "nvfp4"):
        with pytest.raises(ValueError, match="fp8 or none"):
            build(_request(quantization=method), writer=None)
    with pytest.raises(ValueError, match="needs precision bf16"):
        build(_request(precision="fp32"), writer=None)


def test_calibration_tool_records_input_maxima_per_projection():
    import torch

    layers = torch.nn.ModuleDict({"first": torch.nn.Linear(4, 4), "second": torch.nn.Linear(4, 4)})
    maxima, handles = calibrate_fp8_scales.record_maxima(layers, ["first", "second"])
    layers["first"](torch.tensor([[1.0, -3.0, 2.0, 0.5]]))
    layers["first"](torch.tensor([[0.5, 1.0, -2.5, 0.0]]))
    for handle in handles:
        handle.remove()
    assert maxima == {"first": 3.0, "second": 0.0}
    with pytest.raises(KeyError):
        calibrate_fp8_scales.record_maxima(layers, ["third"])
    assert len(calibrate_fp8_scales.PROMPTS) == len(set(calibrate_fp8_scales.PROMPTS))


def test_denoiser_graph_quantizes_exactly_the_recipe():
    trt = pytest.importorskip("tensorrt")
    from families.aura_flow.checkpoint import Checkpoint, DenoiserConfig
    from families.aura_flow.denoiser import build_denoiser
    from families.aura_flow.graph import Graph
    from families.aura_flow.weight_shapes import denoiser_shapes

    config = DenoiserConfig(
        patch_size=2,
        channels=4,
        joint_layers=2,
        single_layers=2,
        heads=2,
        head_dim=16,
        context_dim=24,
        positions=16,
    )
    rng = np.random.default_rng(11)
    weights = {
        name: rng.standard_normal(shape).astype(np.float32) * 0.1
        for name, shape in denoiser_shapes(Checkpoint(config, None, None, 1.0)).items()
    }
    names = quantization.projection_names(2, 2)
    network = trt.Builder(trt.Logger(trt.Logger.WARNING)).create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    )
    graph = Graph(network, "bf16", dict.fromkeys(names, 0.01))
    build_denoiser(graph, weights, config, 4, 4, 3)
    assert graph.quantized_used == set(names)
    layers = [network.get_layer(index).type for index in range(network.num_layers)]
    # One Quantize per quantized GEMM input; the weights get a Dequantize each.
    assert layers.count(trt.LayerType.QUANTIZE) == len(names)
    assert layers.count(trt.LayerType.DEQUANTIZE) == 2 * len(names)


def test_graph_refuses_quantization_outside_bf16():
    trt = pytest.importorskip("tensorrt")
    from families.aura_flow.graph import Graph

    network = trt.Builder(trt.Logger(trt.Logger.WARNING)).create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    )
    with pytest.raises(ValueError, match="needs a BF16 graph"):
        Graph(network, "fp32", {"projection": 0.01})


def _run(trt, torch, network, features):
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    config = builder.create_builder_config()
    profile = builder.create_optimization_profile()
    profile.set_shape("features", (1, 16, 64), (2, 16, 64), (2, 16, 64))
    config.add_optimization_profile(profile)
    plan = builder.build_serialized_network(network, config)
    assert plan is not None
    engine = trt.Runtime(logger).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    x = torch.from_numpy(features).to(device="cuda", dtype=torch.bfloat16)
    assert context.set_input_shape("features", tuple(x.shape))
    result = torch.empty((x.shape[0], 16, 32), device="cuda", dtype=torch.float32)
    assert context.set_tensor_address("features", x.data_ptr())
    assert context.set_tensor_address("result", result.data_ptr())
    stream = torch.cuda.current_stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    return x, result.cpu().numpy()


def _network(trt):
    from families.aura_flow.graph import Graph

    rng = np.random.default_rng(7)
    weight = rng.standard_normal((32, 64)).astype(np.float32)
    network = trt.Builder(trt.Logger(trt.Logger.WARNING)).create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    )
    graph = Graph(network, "bf16", {"projection": quantization.bf16_scale(4.5 / 448)})
    inputs = network.add_input("features", trt.bfloat16, (-1, 16, 64))
    graph.output(graph.cast(graph.linear(inputs, weight, name="projection"), trt.float32), "result")
    assert graph.quantized_used == {"projection"}
    # The network points at the host buffers that the graph owns; keep the graph until the build.
    return network, weight, graph


@pytest.mark.gpu
@pytest.mark.trt
def test_fp8_projection_runs_as_quantized_matmul_with_a_dynamic_batch():
    import tensorrt as trt
    import torch

    network, weight, graph = _network(trt)
    features = np.random.default_rng(8).standard_normal((2, 16, 64)).astype(np.float32)
    x, result = _run(trt, torch, network, features)
    _, single = _run(trt, torch, network, features[:1])
    del graph
    assert np.isfinite(result).all()
    np.testing.assert_allclose(single, result[:1], rtol=0, atol=0)
    input_scale = quantization.bf16_scale(4.5 / 448)
    quantized, weight_scale = quantization.quantize_fp8_weight(weight)
    # The BF16 Quantize multiplies by the BF16 reciprocal of its scale and rounds to BF16 first.
    reciprocal = np.float32(1 / input_scale).astype(ml_dtypes.bfloat16).astype(np.float32)
    activation = (
        (x.float().cpu().numpy() * reciprocal).astype(ml_dtypes.bfloat16).astype(np.float32)
    )
    activation = (
        np.clip(activation, -448, 448).astype(ml_dtypes.float8_e4m3fn).astype(np.float32)
        * input_scale
    )
    expected = activation @ (quantized.astype(np.float32) * weight_scale).T
    exact = x.float().cpu().numpy() @ weight.T
    np.testing.assert_allclose(result, expected, atol=0.1, rtol=0.02)
    # FP8 differs from the unquantized projection, but stays close to it.
    assert 0 < np.abs(result - exact).max() < 0.1 * np.abs(exact).max()
