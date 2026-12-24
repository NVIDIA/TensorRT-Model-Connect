# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""TensorRT regressions for ranges that overflow FP16 intermediates."""

import numpy as np
import pytest


def _execute(trt, torch, plan, named_inputs):
    logger = trt.Logger(trt.Logger.ERROR)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine is not None
    context = engine.create_execution_context()
    inputs = {name: torch.tensor(value, device="cuda") for name, value in named_inputs.items()}
    outputs = {}
    for name, data in inputs.items():
        assert context.set_tensor_address(name, data.data_ptr())
    for index in range(engine.num_io_tensors):
        name = engine.get_tensor_name(index)
        if engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
            assert engine.get_tensor_dtype(name) == trt.float32
            output = torch.empty(tuple(engine.get_tensor_shape(name)), dtype=torch.float32, device="cuda")
            assert context.set_tensor_address(name, output.data_ptr())
            outputs[name] = output
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    return {name: tensor.cpu().numpy() for name, tensor in outputs.items()}


@pytest.mark.gpu
@pytest.mark.trt
def test_fp16_weights_keep_norm_attention_gating_and_logits_finite():
    import tensorrt as trt
    import torch

    from families.deepseek_vl.graph import Graph, create_network, serialize

    logger, builder, network, settings = create_network()
    fp16 = np.float16
    graph = Graph(network, {
        "norm.weight": np.ones(4, dtype=fp16),
        "norm.bias": np.zeros(4, dtype=fp16),
        "mlp.gate_proj.weight": np.array([[1]], dtype=fp16),
        "mlp.up_proj.weight": np.array([[1]], dtype=fp16),
        "mlp.down_proj.weight": np.array([[2**-10]], dtype=fp16),
        "lm_head.weight": np.array([[2, 2]], dtype=fp16),
    })
    inputs = {
        "norm_input": np.array([[384, -320, 512, -256]], dtype=np.float32),
        "query": np.full((1, 1, 8), 256, dtype=np.float32),
        "keys": np.stack((np.full(8, 256), np.full(8, -256)))[None].astype(np.float32),
        "values": np.array([[[3], [-4]]], dtype=np.float32),
        "gating_input": np.array([[512]], dtype=np.float32),
        "logit_input": np.array([[20000, 20000]], dtype=np.float32),
    }
    tensors = {name: network.add_input(name, trt.float32, value.shape) for name, value in inputs.items()}
    graph.mark(graph.norm(tensors["norm_input"], "norm", 1e-6), "rms")
    graph.mark(graph.norm(tensors["norm_input"], "norm", 1e-6, centered=True), "layer")
    graph.mark(graph.attention(tensors["query"], tensors["keys"], tensors["values"], 8 ** -0.5), "attention")
    graph.mark(graph.mlp(tensors["gating_input"], "mlp"), "silu")
    graph.mark(graph.linear(tensors["logit_input"], "lm_head"), "logits")
    actual = _execute(trt, torch, serialize(builder, network, settings), inputs)
    square = inputs["norm_input"].astype(np.float64)
    centered = square - square.mean(axis=-1, keepdims=True)
    with np.errstate(over="ignore", invalid="ignore"):
        unsafe = {
            "rms": np.square(square.astype(fp16)),
            "layer": np.square(centered.astype(fp16)),
            "attention": (inputs["query"] * 8 ** -0.5).astype(fp16) @ inputs["keys"].astype(fp16).swapaxes(-2, -1),
            "silu": np.square(inputs["gating_input"].astype(fp16)),
            "logits": inputs["logit_input"].astype(fp16) @ np.array([[2], [2]], dtype=fp16),
        }
    expected = {
        "rms": square / np.sqrt(np.square(square).mean(axis=-1, keepdims=True) + 1e-6),
        "layer": centered / np.sqrt(np.square(centered).mean(axis=-1, keepdims=True) + 1e-6),
        "attention": np.array([[[3]]]),
        "silu": np.array([[256]]),
        "logits": np.array([[80000]]),
    }
    assert actual.keys() == expected.keys()
    for name, output in actual.items():
        assert not np.isfinite(unsafe[name]).all(), name
        np.testing.assert_allclose(output, expected[name], rtol=1e-6, atol=1e-6)


@pytest.mark.gpu
@pytest.mark.trt
def test_projections_are_bf16_gemms_with_fp32_range_and_the_head_stays_fp32():
    import ml_dtypes
    import tensorrt as trt
    import torch

    from families.deepseek_vl.graph import Graph, create_network, serialize

    logger, builder, network, settings = create_network()
    weight = np.array([[1.0, 2**-9], [3.0, 1.0]], dtype=np.float16)
    graph = Graph(network, {"mlp.up_proj.weight": weight, "lm_head.weight": weight})
    inputs = {"projection_input": np.array([[70001.0, 1.0]], dtype=np.float32)}
    tensor = network.add_input("projection_input", trt.float32, (1, 2))
    graph.mark(graph.linear(tensor, "mlp.up_proj"), "projection")
    graph.mark(graph.linear(tensor, "lm_head"), "head")
    actual = _execute(trt, torch, serialize(builder, network, settings), inputs)
    bf16 = ml_dtypes.bfloat16
    rounded = inputs["projection_input"].astype(bf16).astype(np.float32)
    projection = (rounded @ weight.astype(bf16).astype(np.float32).T).astype(bf16).astype(np.float32)
    # FP16 operands would overflow at 70001; FP32 operands keep 70001 and the 2**-9 term.
    np.testing.assert_array_equal(actual["projection"], projection)
    np.testing.assert_allclose(actual["head"], inputs["projection_input"] @ weight.astype(np.float32).T,
                               rtol=1e-6)
    assert not np.array_equal(actual["projection"], actual["head"])
