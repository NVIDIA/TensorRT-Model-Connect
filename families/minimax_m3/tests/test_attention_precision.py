# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Independent Decimal/rational causal attention checks, including GQA mapping."""

from decimal import Decimal, localcontext
from fractions import Fraction
import os

import numpy as np
import pytest
import torch
from cuda.bindings import runtime as cuda

from families.minimax_m3.precision import add_precision_kernel
from .trt_runner import Runner


@pytest.fixture(scope="module")
def attention():
    status, count = cuda.cudaGetDeviceCount()
    if int(status) != 0 or count == 0:
        pytest.skip("attention precision requires a CUDA GPU")
    if not os.environ.get("TRTMC_RUNTIME_ROOT"):
        pytest.skip("attention precision requires TRTMC_RUNTIME_ROOT")

    def definition(graph):
        query = graph.input("query", (-1, 64, 128))
        key = graph.input("key", (-1, 4, 128))
        value = graph.input("value", (-1, 4, 128))
        return {"result": add_precision_kernel(graph.net, "causal_attention", [query, key, value])}

    return Runner(definition)


@pytest.mark.gpu
@pytest.mark.parametrize("uniform", [False, True])
def test_attention_matches_decimal_probabilities_and_exact_weighted_sum(attention, uniform):
    query = np.zeros((3, 64, 128), np.float32)
    key = np.zeros((3, 4, 128), np.float32)
    values = np.zeros_like(key)
    expected = np.empty_like(query)
    for row in range(3):
        query[row, :, 0] = 0 if uniform else row + 1
        for head in range(4):
            key[row, head, 0] = (row - 1) * (head + 1) / 4
            values[row, head, :] = (row * 3 - 2) * (head + 1) / 8 + np.arange(
                128, dtype=np.float32
            ) / 512
    for row in range(3):
        for head in range(64):
            scores = [
                np.float32(query[row, head, 0] * key[p, head // 16, 0]) * np.float32(128**-0.5)
                for p in range(row + 1)
            ]
            with localcontext() as context:
                context.prec = 80
                exponents = [Decimal(float(s)).exp() for s in scores]
                total = sum(exponents)
                probabilities = [np.float32(float(e / total)) for e in exponents]
            exact = [
                sum(
                    (
                        Fraction(float(probabilities[p]))
                        * Fraction(float(values[p, head // 16, channel]))
                        for p in range(row + 1)
                    ),
                    Fraction(),
                )
                for channel in range(128)
            ]
            expected[row, head, :] = (
                torch.tensor([float(value) for value in exact], dtype=torch.float32)
                .bfloat16()
                .float()
                .numpy()
            )
    actual = attention(query=query, key=key, value=values)["result"]
    np.testing.assert_array_equal(actual, expected)
    # Future keys/values must not influence earlier causal outputs.
    key[2] = 8192
    values[2] = -8192
    changed = attention(query=query, key=key, value=values)["result"]
    np.testing.assert_array_equal(changed[:2], actual[:2])
