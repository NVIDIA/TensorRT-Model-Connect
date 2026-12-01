# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CUDA reductions checked against independent exact and Decimal equations."""

from decimal import Decimal, localcontext
from fractions import Fraction
from itertools import permutations
import os

import numpy as np
import pytest
import torch
from cuda.bindings import runtime as cuda

from families.minimax_m3.precision import add_precision_kernel
from .trt_runner import Runner


@pytest.fixture(scope="module", autouse=True)
def native_precision():
    status, count = cuda.cudaGetDeviceCount()
    if int(status) != 0 or count == 0:
        pytest.skip("routing precision requires a CUDA GPU")
    if not os.environ.get("TRTMC_RUNTIME_ROOT"):
        pytest.skip("routing precision requires TRTMC_RUNTIME_ROOT")


@pytest.mark.gpu
def test_expert_merge_is_invariant_to_slot_order():
    runner = Runner(lambda graph: graph.merge())
    values = [-0.1015625, -0.064453125, -0.0284423828125, -0.373046875]
    weights = [0.6337959170341492, 0.45559805631637573, 0.5365517139434814, 0.3740541934967041]
    exact = sum((Fraction(x) * Fraction(w) for x, w in zip(values, weights)), Fraction())
    assert exact == Fraction(-8539603537, 34359738368)
    for order in permutations(range(4)):
        result = runner(
            residual=np.zeros((1, 6144), np.float32),
            base=np.zeros((1, 6144), np.float32),
            values=np.broadcast_to(
                np.array([values[i] for i in order], np.float32)[None, :, None], (1, 4, 6144)
            ),
            weights=np.array([[weights[i] for i in order]], np.float32),
        )["result"]
        np.testing.assert_array_equal(result, np.full((1, 6144), -0.2490234375, np.float32))


@pytest.mark.gpu
def test_routing_scores_match_decimal_sigmoid_after_exact_dot():
    def definition(graph):
        hidden = graph.input("hidden", (-1, 6144))
        weight = graph.input("weight", (128, 6144))
        return {
            "scores": add_precision_kernel(
                graph.net, "router_scores", [graph.mm(hidden, weight), hidden, weight]
            )
        }

    runner = Runner(definition)
    hidden = np.ones((1, 6144), np.float32)
    weight = np.zeros((128, 6144), np.float32)
    expected = np.empty((1, 128), np.float32)
    for row in range(126):
        weight[row, [0, 1, 32]] = [2.0**24, (row - 64) / 32, -(2.0**24)]
    # The first dot is halfway between FP32 values and rounds to -1.
    # The second is exactly representable in FP32 but rounds to -1 in BF16.
    weight[126, :2] = [-1, -(2.0**-24)]
    weight[127, :2] = [-1, -(2.0**-8)]
    for row in range(128):
        exact = sum((Fraction(float(v)) for v in weight[row]), Fraction())
        with localcontext() as context:
            context.prec = 80
            logit = Decimal(float(np.float32(float(exact))))
            expected[0, row] = float(1 / (1 + (-logit).exp()))
    np.testing.assert_array_equal(runner(hidden=hidden, weight=weight)["scores"], expected)


@pytest.mark.gpu
def test_routing_weights_match_exact_rational_normalization():
    def definition(graph):
        selected = graph.input("selected", (-1, 4))
        return {"weights": add_precision_kernel(graph.net, "router_weights", [selected])}

    runner = Runner(definition)
    selected = np.array(list(permutations([0.125, 0.734375, 0.0078125, 0.9921875])), np.float32)
    expected = np.empty_like(selected)
    for row, values in enumerate(selected):
        exact = [Fraction(float(v)) for v in values]
        for slot, value in enumerate(exact):
            expected[row, slot] = float(2 * value / sum(exact))
    np.testing.assert_array_equal(runner(selected=selected)["weights"], expected)


@pytest.mark.gpu
def test_zero_mass_router_row_remains_invalid():
    from .reference import routing_weights

    def definition(graph):
        selected = graph.input("selected", (-1, 4))
        return {"weights": add_precision_kernel(graph.net, "router_weights", [selected])}

    selected = np.array([[0, 0, 0, 0], [0.125, 0, 0.375, 0]], dtype=np.float32)
    actual = Runner(definition)(selected=selected)["weights"]
    expected = routing_weights(torch.from_numpy(selected)).numpy()
    assert np.isnan(actual[0]).all()
    assert np.isnan(expected[0]).all()
    np.testing.assert_array_equal(actual[1], expected[1])
