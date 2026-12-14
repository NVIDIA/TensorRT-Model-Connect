# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run narrow probes of the production TensorRT precision boundaries."""

import numpy as np
import pytest

from families.pvt_v2.model import Graph
from tools.variant_coverage import covers_variant


def _run_boundary(precision, inputs, operation, *, dtype_override=None, projection_weight=1.0):
    import tensorrt as trt
    import torch

    dtype = {"fp32": trt.float32, "fp16": trt.float16, "bf16": trt.bfloat16}[precision]
    torch_dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[precision]
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    graph = Graph(trt, network, {
        "norm.weight": np.ones(4, dtype=np.float32),
        "norm.bias": np.zeros(4, dtype=np.float32),
        "mlp.weight": np.array([[0.0, 0.01]], dtype=np.float32),
        "mlp.bias": np.array([0.0], dtype=np.float32),
        "projection.weight": np.array([[projection_weight]], dtype=np.float32),
        "projection.bias": np.array([0.0], dtype=np.float32),
    }, dtype)
    if dtype_override == "fp32":
        torch_dtype, dtype = torch.float32, trt.float32
    device_inputs = [torch.tensor(value, device="cuda", dtype=torch_dtype) for value in inputs]
    tensors = [network.add_input(f"x{index}", dtype, tuple(value.shape))
               for index, value in enumerate(device_inputs)]
    result = operation(graph, *tensors)
    assert result.dtype == trt.float32
    result.name = "result"
    network.mark_output(result)
    plan = builder.build_serialized_network(network, config)
    assert plan is not None
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    output = torch.empty(tuple(result.shape), dtype=torch.float32, device="cuda")
    for index, value in enumerate(device_inputs):
        assert context.set_tensor_address(f"x{index}", value.data_ptr())
    assert context.set_tensor_address("result", output.data_ptr())
    stream = torch.cuda.current_stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    return output.cpu().numpy()


@pytest.mark.trt
@pytest.mark.parametrize("precision", ["fp16", "bf16"])
def test_attention_scores_are_scaled_in_fp32(precision):
    query = np.zeros((1, 1, 3136, 32), dtype=np.float32)
    key = np.zeros((1, 1, 49, 32), dtype=np.float32)
    value = np.full((1, 1, 49, 32), 10.0, dtype=np.float32)
    if precision == "fp16":
        query.fill(400)
        key[:, :, 0, :] = 400
        value[:, :, 0, :] = 1
        expected = 1.0
    else:
        query[..., :2] = 1
        key[..., :2] = 1
        key[:, :, -1, 1] = 1.0078125
        value[:, :, -1, :] = 100
        # BF16 QK would round both 2 and 2 + 2^-7 to 2, making all keys equal.
        shifted = np.exp(0.0078125 / np.sqrt(32))
        expected = (48 * 10 + shifted * 100) / (48 + shifted)
    output = _run_boundary(precision, [query, key, value],
                           lambda graph, q, k, v: graph.attention_context(q, k, v, 32))
    assert output.shape == (1, 1, 3136, 32)
    np.testing.assert_allclose(output, expected, rtol=0, atol=1e-5)


@pytest.mark.trt
@covers_variant(precision="fp32")
@covers_variant(precision="fp16")
@covers_variant(precision="bf16")
@pytest.mark.parametrize("precision", ["fp32", "fp16", "bf16"])
def test_layer_norm_keeps_fp32_output(precision):
    output = _run_boundary(precision, [[[[640.0, 0.0, 0.0, 0.0]]]],
                           lambda graph, x: graph.norm(x, "norm"))
    np.testing.assert_allclose(output, [[[np.sqrt(3), -1 / np.sqrt(3), -1 / np.sqrt(3), -1 / np.sqrt(3)]]],
                               rtol=0, atol=1e-6)


@pytest.mark.trt
@pytest.mark.parametrize("precision", ["fp16", "bf16"])
def test_spatial_average_preserves_low_bits(precision):
    ulp = 2 ** (-10 if precision == "fp16" else -7)
    output = _run_boundary(precision, [[[[1.0], [1.0], [1.0], [1.0 + ulp]]]],
                           lambda graph, x: graph.pool(x))
    np.testing.assert_array_equal(output, [[1 + ulp / 4]])


@pytest.mark.trt
@pytest.mark.parametrize("precision", ["fp16", "bf16"])
def test_mlp_down_projection_does_not_round_unbounded_gelu_input(precision):
    output = _run_boundary(
        precision, [[[80000.0, 1.001953125]]], lambda graph, x: graph.mlp_output(x, "mlp"),
        dtype_override="fp32",
    )
    np.testing.assert_allclose(output, [[0.01001953125]], rtol=0, atol=1e-8)


@pytest.mark.trt
@pytest.mark.parametrize(
    ("precision", "weight", "input_value"),
    [("fp16", 80000.0, 0.25), ("fp16", 400.0, 400.0),
     ("bf16", float(np.finfo(np.float32).max), 0.25)],
)
def test_projection_cannot_overflow_before_bias(precision, weight, input_value):
    output = _run_boundary(
        precision, [[[input_value]]], lambda graph, x: graph.project(x, "projection", input_value),
        dtype_override="fp32", projection_weight=weight,
    )
    np.testing.assert_allclose(output, [[input_value * weight]], rtol=1e-6, atol=0)
