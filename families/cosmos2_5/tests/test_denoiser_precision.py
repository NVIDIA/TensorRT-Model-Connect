# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from families.cosmos2_5.denoiser import _Graph


class _CpuNormalization(_Graph):
    """Execute the production normalization arithmetic without TensorRT."""

    def __init__(self):
        pass

    def fp32(self, tensor):
        return np.asarray(tensor, dtype=np.float32)

    def compute(self, tensor):
        bits = self.fp32(tensor).view(np.uint32)
        rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) & np.uint32(0xFFFF0000)
        return rounded.view(np.float32)

    def constant(self, value, *, bf16=False):
        return self.compute(value) if bf16 else self.fp32(value)

    def scalar(self, value, rank):
        return np.full((1,) * rank, value, dtype=np.float32)

    def binary(self, op, left, right):
        return {
            "MAX": np.maximum,
            "PROD": np.multiply,
            "SUM": np.add,
            "SUB": np.subtract,
            "DIV": np.divide,
        }[op](left, right)

    def reduce_last(self, op, tensor):
        return {"AVG": np.mean, "MAX": np.max}[op](tensor, axis=-1, keepdims=True)

    def unary(self, op, tensor):
        return {"ABS": np.abs, "SQRT": np.sqrt, "ISINF": np.isinf}[op](tensor)

    def select(self, condition, yes, no):
        return np.where(condition, yes, no)


@pytest.mark.parametrize("center", [False, True])
def test_normalization_survives_bf16_values_whose_squares_overflow_fp32(center):
    graph = _CpuNormalization()
    value = graph.compute(np.array([[1e30, -1e30]], dtype=np.float32))
    with np.errstate(over="ignore"):
        old_result = value / np.sqrt(np.mean(value * value, axis=-1, keepdims=True) + 1e-6)
    assert not np.allclose(old_result, [[1.0, -1.0]])
    np.testing.assert_array_equal(graph.normalize(value, center=center), [[1.0, -1.0]])


def test_centered_normalization_of_large_constant_rows_is_zero():
    graph = _CpuNormalization()
    value = graph.compute(np.array([[1e38, 1e38, 1e38, 1e38]], dtype=np.float32))
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        actual = graph.normalize(value, center=True)
    np.testing.assert_array_equal(actual, [[0.0, 0.0, 0.0, 0.0]])


def test_qwen_rmsnorm_matches_the_post_reduction_bf16_boundary():
    graph = _CpuNormalization()
    value = np.array([[1, 2]], dtype=np.float32)
    weight = np.array([0.69921875, 1.3984375], dtype=np.float32)

    actual = graph.normalize(value, weight=weight, round_before_weight=True)

    np.testing.assert_array_equal(actual, [[0.443359375, 1.7734375]])
    assert not np.array_equal(graph.normalize(value, weight=weight), actual)


def test_adaln_rounding_preserves_fp32_when_narrowing_would_overflow():
    graph = _CpuNormalization()
    value = np.array([np.finfo(np.float32).max, 1.003], dtype=np.float32)
    assert np.isinf(graph.compute(value)[0])

    actual = graph.round_finite(value)

    np.testing.assert_array_equal(actual, [value[0], 1.0])


def test_cosmos_attention_rmsnorm_uses_provider_epsilon_for_small_keys():
    graph = _CpuNormalization()
    key = np.array([[0.001, 0.0004]], dtype=np.float32)
    weight = np.ones(2, dtype=np.float32)
    expected = graph.compute(key / np.sqrt(np.mean(key**2, axis=-1, keepdims=True) + 1e-5))

    actual = graph.normalize(key, weight=weight, eps=1e-5)

    np.testing.assert_array_equal(actual, expected)
    assert not np.array_equal(actual, graph.normalize(key, weight=weight))
