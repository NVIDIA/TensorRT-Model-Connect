# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check native normalization against the independently checked CPU equations."""

import os
import numpy as np
import pytest
import tensorrt as trt
import torch
from cuda.bindings import runtime as cuda

from families.minimax_m3.graph import Graph
from .reference import norm


@pytest.mark.gpu
@pytest.mark.parametrize("width,heads", [(6144, None), (128, 64), (128, 4)])
def test_bf16_normalization_precision(width, heads):
    status, count = cuda.cudaGetDeviceCount()
    if int(status) != 0 or count == 0:
        pytest.skip("native normalization requires a CUDA GPU")
    if not os.environ.get("TRTMC_RUNTIME_ROOT"):
        pytest.skip("native normalization requires TRTMC_RUNTIME_ROOT")
    shape = (43, width) if heads is None else (2, heads, width)
    values = torch.randn(shape, generator=torch.Generator().manual_seed(7042)).bfloat16().float()
    weight = torch.randn(width, generator=torch.Generator().manual_seed(7043)) * 0.25
    expected = norm(values.double(), weight.double()).float().bfloat16().float().numpy()
    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    profile = builder.create_optimization_profile()
    graph = Graph(network, profile, 128)
    result = graph.norm(
        graph.input("hidden", (-1,) + shape[1:]), graph.input("weight", (width,)), width
    )
    result.name = "result"
    network.mark_output(result)
    config.add_optimization_profile(profile)
    plan = builder.build_serialized_network(network, config)
    assert plan is not None
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    assert context.set_input_shape("hidden", shape)
    actual = np.empty(shape, dtype=np.float32)
    arrays = {"hidden": values.numpy(), "weight": weight.numpy(), "result": actual}
    pointers = {}
    try:
        for name, value in arrays.items():
            status, pointer = cuda.cudaMalloc(value.nbytes)
            assert int(status) == 0
            pointers[name] = pointer
            assert context.set_tensor_address(name, pointer)
            if name != "result":
                assert (
                    int(
                        cuda.cudaMemcpy(
                            pointer,
                            value.ctypes.data,
                            value.nbytes,
                            cuda.cudaMemcpyKind.cudaMemcpyHostToDevice,
                        )[0]
                    )
                    == 0
                )
        assert context.execute_async_v3(0)
        assert (
            int(
                cuda.cudaMemcpy(
                    actual.ctypes.data,
                    pointers["result"],
                    actual.nbytes,
                    cuda.cudaMemcpyKind.cudaMemcpyDeviceToHost,
                )[0]
            )
            == 0
        )
        np.testing.assert_array_equal(actual, expected)
    finally:
        free_statuses = [int(cuda.cudaFree(pointer)[0]) for pointer in pointers.values()]
        assert all(status == 0 for status in free_statuses), free_statuses
