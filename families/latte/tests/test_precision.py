# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import numpy as np
import pytest


def test_builder_rejects_unsupported_precision_before_checkpoint_io():
    from tensorrt_model_connect import BuildRequest

    from families.latte.model import PRECISIONS, build

    assert PRECISIONS == ("fp16", "fp32")
    request = BuildRequest(
        model_dir=Path("nonexistent"),
        output_path=Path("unused.bundle"),
        family="latte",
        task="text_to_video",
        precision="bf16",
    )
    with pytest.raises(ValueError, match="precision fp16 or fp32"):
        build(request, None)


@pytest.mark.trt
def test_constants_keep_the_requested_type():
    import tensorrt as trt

    from families.latte.graph_ops import Graph

    builder = trt.Builder(trt.Logger(trt.Logger.ERROR))
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    graph = Graph(network)
    values = np.ones((2, 3), dtype=np.float32)
    assert graph.constant(values).dtype == trt.float32
    assert graph.constant(values, trt.float16).dtype == trt.float16
    assert graph.constant(values, trt.bfloat16).dtype == trt.bfloat16
    assert graph.constant(np.arange(3), trt.int32).dtype == trt.int32
    with pytest.raises(ValueError, match="overflows FP16"):
        graph.constant(np.full((1,), 1e6, dtype=np.float32), trt.float16)
    with pytest.raises(ValueError, match="non-finite"):
        graph.constant(np.full((1,), np.inf, dtype=np.float32), trt.bfloat16)


@pytest.mark.gpu
def test_fp16_fused_cross_attention_broadcasts_the_caption_and_masks_padding():
    import tensorrt as trt
    import torch

    from families.latte.graph_ops import Graph

    frames, heads, queries, keys, width, valid = 4, 2, 32, 12, 72, 5
    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    graph = Graph(network)
    query = network.add_input("query", trt.float32, (frames, heads, queries, width))
    key = network.add_input("key", trt.float32, (1, heads, keys, width))
    value = network.add_input("value", trt.float32, (1, heads, keys, width))
    bias = network.add_input("bias", trt.float32, (1, 1, 1, keys))
    attended = graph.fused_attention(
        *(graph.cast(tensor, trt.float16) for tensor in (query, key, value)), bias
    )
    output = graph.cast(attended, trt.float32)
    output.name = "output"
    network.mark_output(output)
    config = builder.create_builder_config()
    plan = builder.build_serialized_network(network, config)
    assert plan is not None
    engine = trt.Runtime(logger).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()

    generator = torch.Generator("cuda").manual_seed(0)
    q = torch.randn((frames, heads, queries, width), device="cuda", generator=generator) * 0.1
    k = torch.randn((1, heads, keys, width), device="cuda", generator=generator)
    v = torch.randn((1, heads, keys, width), device="cuda", generator=generator)
    mask = torch.zeros((1, 1, 1, keys), device="cuda")
    mask[..., valid:] = -1e30
    result = torch.empty_like(q)
    for name, tensor in {"query": q, "key": k, "value": v, "bias": mask, "output": result}.items():
        assert context.set_tensor_address(name, tensor.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    weights = torch.softmax(q @ k[..., :valid, :].transpose(-1, -2), dim=-1)
    expected = weights @ v[..., :valid, :]
    torch.testing.assert_close(result, expected, atol=5e-3, rtol=5e-3)
