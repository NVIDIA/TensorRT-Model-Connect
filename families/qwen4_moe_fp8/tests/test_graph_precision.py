# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Execute the graph's FP32 scale and normalization paths on a tiny engine."""

import numpy as np
import ml_dtypes
import pytest

from ..fp8 import round_activation_blocks


@pytest.mark.trt
def test_large_bf16_rms_and_per_block_fp8_rounding():
    torch = pytest.importorskip("torch")
    trt = pytest.importorskip("tensorrt")
    if not torch.cuda.is_available():
        pytest.skip("TensorRT precision test requires CUDA")
    from ..attention import _rotate
    from ..experts import _round_activations
    from ..graph import Graph
    from ..vision import _patch_convolution_bias

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    graph = Graph(network, None)
    inp = network.add_input("input_values", trt.float32, (5, 128))
    dots = network.add_input("dots", trt.float32, (1, 4))
    rotary = network.add_input("angles", trt.float32, (1, 64))
    query = network.add_input("query_values", trt.float32, (1, 1, 128))
    patch_dots = network.add_input("patch_dots", trt.float32, (1, 4))
    rounded = _round_activations(graph, inp, 128)
    rms = graph.rms(graph.bf16(inp), 1e-6, 1, graph.constant(1.0, np.float32))
    normalized = graph.layer_norm(
        graph.bf16(inp), 1e-6, 1, graph.constant(1.0, np.float32), graph.constant(0.0, np.float32)
    )
    score_scale = 72**-0.5
    scores = graph.attention_scores(dots, score_scale)
    rotated = graph.f32(_rotate(graph, graph.bf16(query), rotary))
    max_bf16 = float(ml_dtypes.finfo(ml_dtypes.bfloat16).max)
    patch_bias = np.array([[2**-8, -(2**-8), -max_bf16, max_bf16]], dtype=np.float32)
    projected = graph.f32(_patch_convolution_bias(graph, patch_dots, graph.constant(patch_bias)))
    for key, output in (
        ("rounded", rounded),
        ("rms", rms),
        ("centered_norm", normalized),
        ("scores", scores),
        ("rotated", rotated),
        ("projected", projected),
    ):
        output.name = key
        network.mark_output(output)
    options = builder.create_builder_config()
    options.clear_flag(trt.BuilderFlag.TF32)
    plan = builder.build_serialized_network(network, options)
    assert plan is not None
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine is not None
    context = engine.create_execution_context()
    assert context is not None
    values = np.zeros((5, 128), dtype=np.float32)
    values[0, :5] = [448, 1.0625, 1.1875, -1.0625, -1.1875]
    values[3, :3] = [49, 133 / 1024, -133 / 1024]
    values[4, :2] = [2**-124, -(2**-125)]
    values[1, :3] = [float(2**100), float(2**99), -float(2**98)]
    values[2] = float(2**100)
    x = torch.as_tensor(values, device="cuda")
    wide_scores = np.array(
        [[3.17, -5.271, np.finfo(np.float32).max, -np.finfo(np.float32).max]], np.float32
    )
    rotary_angles = np.linspace(-0.98, 0.93, 64, dtype=np.float32).reshape(1, 64)
    query_values = np.linspace(-2.1, 2.7, 128, dtype=np.float32).reshape(1, 1, 128)
    projection_values = np.array(
        [[1.003, -1.003, np.finfo(np.float32).max, -np.finfo(np.float32).max]], np.float32
    )
    extra_inputs = {
        "dots": torch.as_tensor(wide_scores, device="cuda"),
        "angles": torch.as_tensor(rotary_angles, device="cuda"),
        "query_values": torch.as_tensor(query_values, device="cuda"),
        "patch_dots": torch.as_tensor(projection_values, device="cuda"),
    }
    outputs = {name: torch.empty_like(x) for name in ("rounded", "rms", "centered_norm")}
    outputs["scores"] = torch.empty_like(extra_inputs["dots"])
    outputs["rotated"] = torch.empty_like(extra_inputs["query_values"])
    outputs["projected"] = torch.empty_like(extra_inputs["patch_dots"])
    assert context.set_tensor_address("input_values", x.data_ptr())
    for name, tensor in extra_inputs.items():
        assert context.set_tensor_address(name, tensor.data_ptr())
    for name, result in outputs.items():
        assert context.set_tensor_address(name, result.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    np.testing.assert_allclose(
        outputs["rounded"].cpu().numpy(), round_activation_blocks(values), rtol=1e-6
    )
    # Squaring in either BF16 or unscaled FP32 overflows the second row.
    wide = values.astype(np.float64)
    expected = wide / np.sqrt(np.mean(wide**2, axis=1, keepdims=True) + 1e-6)
    np.testing.assert_allclose(outputs["rms"].cpu().numpy(), expected, rtol=2e-3, atol=1e-6)
    centered = wide - wide.mean(axis=1, keepdims=True)
    expected = centered / np.sqrt(np.mean(centered**2, axis=1, keepdims=True) + 1e-6)
    np.testing.assert_allclose(
        outputs["centered_norm"].cpu().numpy(), expected, rtol=2e-3, atol=1e-6
    )

    def bf16(x):
        return x.astype(ml_dtypes.bfloat16).astype(np.float32)

    wide_scores[:, :2] = bf16(wide_scores[:, :2])
    np.testing.assert_array_equal(
        outputs["scores"].cpu().numpy(), bf16(wide_scores * np.float32(score_scale))
    )
    left, right, rest = np.split(bf16(query_values), [32, 64], axis=-1)
    cos, sin = np.split(bf16(rotary_angles)[:, None], 2, axis=-1)
    exact = np.concatenate(
        (
            bf16(bf16(left * cos) - bf16(right * sin)),
            bf16(bf16(right * cos) + bf16(left * sin)),
            rest,
        ),
        axis=-1,
    )
    np.testing.assert_array_equal(outputs["rotated"].cpu().numpy(), exact)
    projection_values[:, :2] = bf16(projection_values[:, :2])
    np.testing.assert_array_equal(
        outputs["projected"].cpu().numpy(), bf16(projection_values + patch_bias)
    )


@pytest.mark.trt
def test_qsa_masks_unselected_complete_block_and_retains_causal_tail():
    torch = pytest.importorskip("torch")
    trt = pytest.importorskip("tensorrt")
    if not torch.cuda.is_available():
        pytest.skip("TensorRT QSA test requires CUDA")
    from ..attention import _valid_keys
    from ..graph import Graph

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    graph = Graph(network, None)
    scores = network.add_input("scores", trt.float32, (1, 515))
    position = network.add_input("position", trt.int32, (1, 1))
    mask = _valid_keys(graph, scores, position, 2060)
    mask.name = "admitted"
    network.mark_output(mask)
    options = builder.create_builder_config()
    plan = builder.build_serialized_network(network, options)
    assert plan is not None
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine is not None
    context = engine.create_execution_context()
    assert context is not None
    values = torch.arange(515, 0, -1, dtype=torch.float32, device="cuda").reshape(1, 515)
    slot = torch.tensor([[2052]], dtype=torch.int32, device="cuda")
    result = torch.empty((1, 2060), dtype=torch.bool, device="cuda")
    assert context.set_tensor_address("scores", values.data_ptr())
    assert context.set_tensor_address("position", slot.data_ptr())
    assert context.set_tensor_address("admitted", result.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    expected = np.zeros((1, 2060), dtype=bool)
    expected[:, :2048] = True
    expected[:, 2052] = True
    np.testing.assert_array_equal(result.cpu().numpy(), expected)


@pytest.mark.trt
def test_delta_decay_stays_finite_when_rate_and_softplus_cancel():
    torch = pytest.importorskip("torch")
    trt = pytest.importorskip("tensorrt")
    if not torch.cuda.is_available():
        pytest.skip("TensorRT decay test requires CUDA")
    from ..delta import _decay
    from ..graph import Graph

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    graph = Graph(network, None)
    activation = network.add_input("activation", trt.float32, (1, 5))
    log_rate = network.add_input("log_rate", trt.float32, (1, 5))
    output = _decay(graph, activation, log_rate)
    output.name = "decay"
    network.mark_output(output)
    settings = builder.create_builder_config()
    plan = builder.build_serialized_network(network, settings)
    assert plan is not None
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine is not None
    context = engine.create_execution_context()
    assert context is not None
    a = torch.tensor([[-100.0, -500.0, 4.0, -1.0, -15.0]], device="cuda")
    rate = torch.tensor([[100.0, 505.0, 0.2, -0.5, 15.0]], device="cuda")
    out = torch.empty_like(a)
    assert context.set_tensor_address("activation", a.data_ptr())
    assert context.set_tensor_address("log_rate", rate.data_ptr())
    assert context.set_tensor_address("decay", out.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)

    expected = np.exp(
        -np.exp(
            rate.cpu().numpy().astype(np.float64)
            + np.log(np.logaddexp(0.0, a.cpu().numpy().astype(np.float64)))
        )
    ).astype(np.float32)
    np.testing.assert_allclose(out.cpu().numpy(), expected, rtol=2e-6, atol=1e-7)
