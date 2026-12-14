# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest


@pytest.mark.gpu
@pytest.mark.trt
def test_vae_attention_preserves_fp32_logits():
    import tensorrt as trt
    import torch

    from families.prx.graph import Graph
    from families.prx.vae import _decoder_context

    # At the real 1024-pixel profile's key count, these first-key scores are
    # +92681.9 and -92681.9. A narrowing to FP16 before softmax produces an inf.
    dim, keys = 512, 128 * 128
    device = torch.device("cuda")
    query = torch.full((1, 2, dim), 64.0, device=device, dtype=torch.bfloat16)
    query[:, 1] = -64.0
    key = torch.zeros((1, keys, dim), device=device, dtype=torch.bfloat16)
    key[:, 0] = 64.0
    value = torch.ones_like(key)
    value[:, 0] = 3.0
    expected = torch.ones_like(query)
    expected[:, 0] = 3.0

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    graph = Graph(network, "bf16")
    tensors = {"query": query, "key": key, "value": value}
    inputs = [
        network.add_input(name, trt.bfloat16, tensor.shape) for name, tensor in tensors.items()
    ]
    output = _decoder_context(graph, *inputs)
    reductions = [layer for layer in network if layer.type == trt.LayerType.SOFTMAX]
    assert len(reductions) == 1
    assert reductions[0].get_input(0).dtype == trt.float32
    assert tuple(reductions[0].get_input(0).shape) == (1, 2, keys)
    output.name = "context"
    network.mark_output(output)
    options = builder.create_builder_config()
    options.clear_flag(trt.BuilderFlag.TF32)
    plan = builder.build_serialized_network(network, options)
    assert plan is not None
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine is not None
    context = engine.create_execution_context()
    actual = torch.empty_like(query)
    tensors["context"] = actual
    for name, tensor in tensors.items():
        assert context.set_tensor_address(name, tensor.data_ptr())
    stream = torch.cuda.current_stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)
