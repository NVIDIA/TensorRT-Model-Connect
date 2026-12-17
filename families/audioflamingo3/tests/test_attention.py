# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Isolated TensorRT coverage of Audio Flamingo 3 decoder attention."""

from types import SimpleNamespace

import pytest

from tools.variant_coverage import covers_variant

pytestmark = pytest.mark.gpu


def _check_grouped_attention(precision: str) -> None:
    import tensorrt as trt
    import torch

    from families.audioflamingo3.decoder import _allowed, _attention
    from families.audioflamingo3.graph import Graph, builder_config, new_network, serialize

    work = trt.bfloat16 if precision == "bf16" else trt.float32
    dtype = torch.bfloat16 if precision == "bf16" else torch.float32
    builder, network, logger = new_network(False)
    graph = Graph(network, work, None)
    config = SimpleNamespace(text=SimpleNamespace(num_heads=4, num_kv_heads=2, head_dim=8))
    query = network.add_input("query", work, (2, 4, 8))
    keys = network.add_input("keys", work, (4, 16))
    values = network.add_input("values", work, (4, 16))
    allowed = _allowed(graph, graph.ints([0, 1], (2,)), graph.ints([0, 1], (2,)))
    output = graph.fp32(_attention(graph, query, keys, values, allowed, config))
    output.name = "context"
    network.mark_output(output)
    plan = serialize(builder, network, builder_config(builder, precision), "unit-test attention")
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine is not None
    context = engine.create_execution_context()
    assert context is not None

    query_data = torch.zeros((2, 4, 8), dtype=dtype, device="cuda")
    key_data = torch.zeros((4, 16), dtype=dtype, device="cuda")
    # The placeholder values cannot enter either row. The first row also cannot
    # see the last row, and each pair of query heads shares one value head.
    rows = torch.tensor([[1000, -1000], [2, 20], [4, 40], [6, 60]], dtype=dtype)
    value_data = rows.repeat_interleave(8, dim=1).to("cuda")
    actual = torch.empty((2, 32), dtype=torch.float32, device="cuda")
    for name, tensor in (("query", query_data), ("keys", key_data), ("values", value_data), ("context", actual)):
        assert context.set_tensor_address(name, tensor.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()

    # Equal scores give uniform probabilities over the visible values. Round
    # those probabilities to the engine precision before the FP32 value product.
    third = torch.tensor(1 / 3, dtype=dtype).float()
    expected = torch.stack([rows[1:3].float().mean(dim=0), rows[1:].float().sum(dim=0) * third])
    expected = expected.to(dtype).float().repeat_interleave(16, dim=1)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=1e-5)


@covers_variant(precision="bf16")
def test_bf16_grouped_attention_masks_cache_placeholder_and_future_rows():
    _check_grouped_attention("bf16")


@covers_variant(precision="fp32")
def test_fp32_grouped_attention_masks_cache_placeholder_and_future_rows():
    _check_grouped_attention("fp32")
