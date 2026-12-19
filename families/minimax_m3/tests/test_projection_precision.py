# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise exact reduction, cancellation, rounding, and safe fallback on CUDA."""

from fractions import Fraction

import numpy as np
import pytest
import torch
from cuda.bindings import runtime as cuda

from .trt_runner import Runner


@pytest.fixture(scope="module", params=["mx", "nv"])
def projection(request):
    status, count = cuda.cudaGetDeviceCount()
    if int(status) != 0 or count == 0:
        pytest.skip("projection precision requires a CUDA GPU")

    def definition(graph):
        result = graph.projection(graph.input("x", (-1, 128)), "w", 1, 128, request.param)
        return {"result": result, "exact": graph.precision_checks[-1]}

    return Runner(definition)


@pytest.mark.gpu
@pytest.mark.parametrize("numerator", [337, 335, -337, -335])
@pytest.mark.parametrize("reverse", [False, True])
def test_projection_cancellation_and_bf16_ties(projection, numerator, reverse):
    x = np.ones((1, 128), np.float32)
    w = np.zeros((1, 128), np.float32)
    sign = 1 if numerator > 0 else -1
    last = 1 if abs(numerator) == 337 else -1
    # Cancel large terms within one source block. Remaining independent blocks
    # form a BF16 midpoint, testing both tie parities and both signs.
    w[0, [0, 16, 32, 64, 96]] = [
        sign * 2.0**24,
        -sign * 2.0**24,
        sign * 5 / 64,
        sign / 256,
        sign * last / 4096,
    ]
    exact = sum((Fraction(float(v)) for v in w[0]), Fraction())
    assert exact == Fraction(numerator, 4096)
    if reverse:
        x, w = x[:, ::-1], w[:, ::-1]
    result = projection(x=x, w=w)
    assert int(result["exact"]) == 1
    expected = torch.tensor([[float(exact)]]).bfloat16().float().numpy()
    np.testing.assert_array_equal(result["result"], expected)


@pytest.mark.gpu
def test_unrepresentable_tiny_inputs_use_fp32_fallback(projection):
    x = np.zeros((1, 128), np.float32)
    w = np.zeros((1, 128), np.float32)
    x[0, 0], w[0, 0] = 1e-30, 1
    result = projection(x=x, w=w)
    assert int(result["exact"]) == 0
    expected = torch.tensor([[1e-30]]).bfloat16().float().numpy()
    np.testing.assert_array_equal(result["result"], expected)


@pytest.mark.gpu
def test_nv_outer_scale_precedes_bf16_projection_rounding():
    status, count = cuda.cudaGetDeviceCount()
    if int(status) != 0 or count == 0:
        pytest.skip("projection precision requires a CUDA GPU")

    def definition(graph):
        x = graph.input("x", (-1, 128))
        outer = graph.input("outer", (-1, 1))
        return {"result": graph.projection(x, "w", 1, 128, "nv", outer)}

    w = np.zeros((1, 128), np.float32)
    w[0, [0, 1, 2]] = [5 / 64, 1 / 256, 1 / 4096]
    outer = torch.tensor([[0.5001]], dtype=torch.float32)
    expected = (torch.tensor([[337 / 4096]]) * outer).bfloat16().float().numpy()
    actual = Runner(definition)(x=np.ones((1, 128), np.float32), w=w, outer=outer.numpy())
    np.testing.assert_array_equal(actual["result"], expected)
