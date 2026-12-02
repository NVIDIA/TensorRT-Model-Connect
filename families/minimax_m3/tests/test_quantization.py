# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise BF16 activation scales and exact FP4 midpoint rounding on TensorRT."""

import numpy as np
import pytest
import tensorrt as trt
import torch
from cuda.bindings import runtime as cuda

from families.minimax_m3.graph import Graph
from .reference import quantize


def execute(kind, values):
    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    config.clear_flag(trt.BuilderFlag.TF32)
    config.builder_optimization_level = 1
    profile = builder.create_optimization_profile()
    graph = Graph(network, profile, 128)
    result = graph.quantize(graph.input("hidden", (-1, 6144)), kind)
    result.name = "result"
    network.mark_output(result)
    config.add_optimization_profile(profile)
    plan = builder.build_serialized_network(network, config)
    assert plan is not None
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    assert context.set_input_shape("hidden", values.shape)
    actual = np.empty_like(values)
    pointers = []
    try:
        for name, value in [("hidden", values), ("result", actual)]:
            status, pointer = cuda.cudaMalloc(value.nbytes)
            assert int(status) == 0
            pointers.append(pointer)
            assert context.set_tensor_address(name, pointer)
        assert (
            int(
                cuda.cudaMemcpy(
                    pointers[0],
                    values.ctypes.data,
                    values.nbytes,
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
                    pointers[1],
                    actual.nbytes,
                    cuda.cudaMemcpyKind.cudaMemcpyDeviceToHost,
                )[0]
            )
            == 0
        )
        return actual
    finally:
        free_statuses = [int(cuda.cudaFree(pointer)[0]) for pointer in pointers]
        assert all(status == 0 for status in free_statuses), free_statuses


@pytest.mark.gpu
@pytest.mark.parametrize("kind", ["nv", "mx"])
def test_bf16_scale_sweep_and_fp4_round_to_even(kind):
    status, count = cuda.cudaGetDeviceCount()
    if int(status) != 0 or count == 0:
        pytest.skip("TensorRT activation quantization requires a CUDA GPU")
    block = 16 if kind == "nv" else 32
    # Every positive BF16 mantissa across 17 exponents, including subnormal
    # FP8 scales. NVFP4 inputs include all seven signed rounding midpoints.
    maxima = torch.arange(119 * 128, 136 * 128, dtype=torch.int16).view(torch.bfloat16).float()
    per_row = 6144 // block
    maxima = torch.cat([maxima, maxima[: (-maxima.numel()) % per_row]])
    if kind == "nv":
        scales = (maxima / 6).to(torch.float8_e4m3fn).float()
        ties = torch.tensor(
            [0.25, -0.25, 0.75, -0.75, 1.25, -1.25, 1.75, -1.75, 2.5, -2.5, 3.5, -3.5, 5, -5, 0]
        )
        grouped = torch.cat([maxima[:, None], scales[:, None] * ties], -1)
    else:
        grouped = maxima[:, None] * torch.linspace(-1, 1, block)[None]
    values = grouped.to(torch.bfloat16).float().reshape(-1, 6144)
    np.testing.assert_array_equal(execute(kind, values.numpy()), quantize(values, kind).numpy())
