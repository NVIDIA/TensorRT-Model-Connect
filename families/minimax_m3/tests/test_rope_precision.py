# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Decimal phase tables and exact-rational rotation, independent of the graph."""

from decimal import Decimal, localcontext
from fractions import Fraction
import os

import numpy as np
import pytest
import torch
from cuda.bindings import runtime as cuda

from .reference import Reference
from .trt_runner import Runner


def decimal_coefficients(position, frequency):
    with localcontext() as context:
        context.prec = 80
        phase = Decimal(position) / (Decimal(10_000_000) ** (Decimal(2 * frequency) / 64))
        cosine, sine = Decimal(1), phase
        cos_term, sin_term = Decimal(1), phase
        for index in range(1, 80):
            cos_term *= -(phase * phase) / ((2 * index - 1) * (2 * index))
            sin_term *= -(phase * phase) / ((2 * index) * (2 * index + 1))
            cosine += cos_term
            sine += sin_term
        return [float(torch.tensor(float(x), dtype=torch.float32)) for x in (cosine, sine)]


@pytest.mark.parametrize(
    "position,frequency,left,right",
    [
        (4, 6, -0.376953125, 0.298828125),
        (1, 0, 32768, 32768),
        (2, 12, 31.75, -12.125),
    ],
)
def test_reference_rotation_matches_decimal_table_and_exact_products(
    position, frequency, left, right
):
    values = torch.zeros((position + 1, 1, 128), dtype=torch.float32)
    values[position, 0, frequency] = left
    values[position, 0, frequency + 32] = right
    c, s = map(Fraction, decimal_coefficients(position, frequency))
    expected = [Fraction(left) * c - Fraction(right) * s, Fraction(right) * c + Fraction(left) * s]
    wanted = torch.tensor([float(x) for x in expected], dtype=torch.float32)
    actual = Reference.rope(values)[position, 0, [frequency, frequency + 32]]
    torch.testing.assert_close(actual, wanted, rtol=0, atol=0)
    if position == 4:
        assert actual[1].bfloat16().item() == 0.2197265625


@pytest.mark.gpu
@pytest.mark.parametrize("heads", [4, 64])
def test_native_rotation_matches_independent_reference_across_capacity(heads):
    status, count = cuda.cudaGetDeviceCount()
    if int(status) != 0 or count == 0:
        pytest.skip("rotary precision requires a CUDA GPU")
    if not os.environ.get("TRTMC_RUNTIME_ROOT"):
        pytest.skip("rotary precision requires the native precision module")

    def definition(graph):
        return {"result": graph.rope(graph.input("hidden", (-1, heads, 128)), heads)}

    values = (
        torch.randn((128, heads, 128), generator=torch.Generator().manual_seed(7048))
        .bfloat16()
        .float()
    )
    expected = Reference.rope(values).bfloat16().float().numpy()
    actual = Runner(definition)(hidden=values.numpy())["result"]
    np.testing.assert_array_equal(actual, expected)
