# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Independent exact-rational fixtures for projection rounding boundaries."""

from fractions import Fraction
from decimal import Decimal, localcontext
from itertools import permutations

import pytest
import torch

from .reference import Reference, weighted_expert_sum, routing_scores, routing_weights


class FixtureReference(Reference):
    def __init__(self, weight):
        self.precision = "bf16"
        self.fixture_weight = weight

    def weight(self, prefix):
        return self.fixture_weight


@pytest.mark.parametrize("numerator", [337, 335, -337, -335])
@pytest.mark.parametrize("reverse", [False, True])
def test_projection_midpoint_rounding_survives_cancellation(numerator, reverse):
    # All nonzero operands have at most four significand bits and can be
    # represented by the source MXFP8 format with independent block scales.
    # The exact small result survives cancellation of the two large terms.
    values = torch.ones((1, 160), dtype=torch.float32)
    weight = torch.zeros((1, 160), dtype=torch.float32)
    sign = 1 if numerator > 0 else -1
    last = 1 if abs(numerator) == 337 else -1
    weight[0, [0, 32, 64, 96, 128]] = torch.tensor(
        [sign * 2.0**24, sign * 5 / 64, sign / 256, sign * last / 4096, -sign * 2.0**24]
    )
    exact = sum(
        (Fraction(float(a)) * Fraction(float(b)) for a, b in zip(values[0], weight[0])),
        Fraction(),
    )
    assert exact == Fraction(numerator, 4096)
    if reverse:
        values, weight = values.flip(-1), weight.flip(-1)
    expected = torch.tensor([[float(exact)]], dtype=torch.float32).to(torch.bfloat16).float()
    actual = FixtureReference(weight).linear(values, "projection")
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "row,column,expected", [(3, 4412, 0.88671875), (14, 3003, -0.83203125), (42, 1891, 0.328125)]
)
def test_normalization_matches_independent_decimal_equations(row, column, expected):
    values = torch.randn((43, 6144), generator=torch.Generator().manual_seed(7042))
    values = values.bfloat16().float()[row : row + 1]
    weight = torch.randn(6144, generator=torch.Generator().manual_seed(7043)) * 0.25
    variance = sum((Fraction(float(x)) ** 2 for x in values[0]), Fraction()) / 6144
    variance += Fraction(1, 1_000_000)
    numerator = Fraction(float(values[0, column])) * (1 + Fraction(float(weight[column])))
    with localcontext() as context:
        context.prec = 80
        precise = (Decimal(numerator.numerator) / Decimal(numerator.denominator)) / (
            Decimal(variance.numerator) / Decimal(variance.denominator)
        ).sqrt()
    wanted = torch.tensor(float(precise), dtype=torch.float32).bfloat16().float()
    assert wanted.item() == expected
    actual = FixtureReference(weight).normalize(values, weight)[0, column]
    torch.testing.assert_close(actual, wanted, rtol=0, atol=0)


@pytest.mark.parametrize("order", list(permutations(range(4))))
def test_weighted_expert_sum_matches_exact_rational_value(order):
    values = [-0.1015625, -0.064453125, -0.0284423828125, -0.373046875]
    weights = [0.6337959170341492, 0.45559805631637573, 0.5365517139434814, 0.3740541934967041]
    exact = sum((Fraction(x) * Fraction(w) for x, w in zip(values, weights)), Fraction())
    assert exact == Fraction(-8539603537, 34359738368)
    actual = weighted_expert_sum(
        torch.tensor([[[values[i]] for i in order]], dtype=torch.float32),
        torch.tensor([[weights[i] for i in order]], dtype=torch.float32),
    )
    expected = torch.tensor([[float(exact)]], dtype=torch.float32)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual.bfloat16().item() == -0.2490234375


@pytest.mark.parametrize("logit", [-2.0, -0.5, 0.0, 0.5, 2.0])
def test_routing_sigmoid_matches_decimal(logit):
    with localcontext() as context:
        context.prec = 80
        expected = float(1 / (1 + (-Decimal(logit)).exp()))
    actual = routing_scores(torch.tensor([logit], dtype=torch.float32))
    torch.testing.assert_close(actual, torch.tensor([expected]), rtol=0, atol=0)


def test_routing_normalization_matches_exact_rational_arithmetic():
    values = [0.125, 0.734375, 0.0078125, 0.9921875]
    exact = [Fraction(x) for x in values]
    expected = torch.tensor([[float(2 * value / sum(exact)) for value in exact]])
    actual = routing_weights(torch.tensor([values]))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_router_dot_retains_small_term_after_exact_cancellation():
    weight = torch.tensor([[2.0**24, 1.0, -(2.0**24)]])
    actual = FixtureReference(weight).linear(torch.ones((1, 3)), "layer.block_sparse_moe.gate")
    torch.testing.assert_close(actual, torch.tensor([[1.0]]), rtol=0, atol=0)


def test_projection_outer_scale_is_applied_before_bf16_rounding():
    values = torch.ones((1, 3))
    weight = torch.tensor([[5 / 64, 1 / 256, 1 / 4096]])
    outer = torch.tensor([[0.5001]], dtype=torch.float32)
    actual = FixtureReference(weight).linear(values, "expert.w1", outer)
    exact_dot = torch.tensor([[337 / 4096]], dtype=torch.float32)
    expected = (exact_dot * outer).bfloat16().float()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual.item() != (exact_dot.bfloat16().float() * outer).bfloat16().item()
