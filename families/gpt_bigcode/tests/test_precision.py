# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the production arithmetic ordering with adversarial float32 tensors."""

from types import SimpleNamespace

import numpy as np
import pytest

pytestmark = pytest.mark.trt


class ArrayLayer:
    def __init__(self, value):
        self.value = value

    def get_output(self, index):
        assert index == 0
        return self.value


class ArraySoftmax(ArrayLayer):
    axes: int

    def get_output(self, index):
        assert index == 0 and self.axes == 8
        scores = self.value
        exponentials = np.exp(scores - scores.max(axis=-1, keepdims=True))
        return exponentials / exponentials.sum(axis=-1, keepdims=True)


class ArrayNetwork:
    """Evaluate the graph's elementwise and attention operations in FP32."""

    def __init__(self, trt):
        self.trt = trt

    def add_activation(self, x, op):
        assert op == self.trt.ActivationType.TANH
        return ArrayLayer(np.tanh(x))

    def add_constant(self, shape, weights):
        return ArrayLayer(weights.numpy().reshape(shape))

    def add_elementwise(self, a, b, op):
        operation = self.trt.ElementWiseOperation
        return ArrayLayer(
            {
                operation.PROD: np.multiply,
                operation.SUM: np.add,
                operation.MAX: np.maximum,
                operation.MIN: np.minimum,
                operation.DIV: np.divide,
            }[op](a, b)
        )

    def add_matrix_multiply(self, a, op_a, b, op_b):
        operation = self.trt.MatrixOperation
        assert op_a == operation.NONE
        assert op_b in (operation.NONE, operation.TRANSPOSE)
        return ArrayLayer(a @ (b.swapaxes(-1, -2) if op_b == operation.TRANSPOSE else b))

    def add_select(self, condition, matched, other):
        return ArrayLayer(np.where(condition, matched, other))

    def add_softmax(self, scores):
        return ArraySoftmax(scores)


def test_gelu_tails_do_not_overflow():
    import tensorrt as trt

    from families.gpt_bigcode.graph import _Network, _gelu_new

    x = np.array([[-1e30], [0], [1e30]], dtype=np.float32)
    with np.errstate(over="raise", invalid="raise"):
        actual = _gelu_new(_Network(ArrayNetwork(trt)), x)
    np.testing.assert_array_equal(actual, np.maximum(x, 0))


def test_attention_scales_before_matmul_and_excludes_masked_positions():
    import tensorrt as trt

    from families.gpt_bigcode.graph import _Network, _attention

    magnitude = np.float32(np.finfo(np.float32).max * 0.75)
    query = np.zeros((1, 1, 2, 64), dtype=np.float32)
    query[0, 0, 0, :2] = magnitude
    query[0, 0, 1, :2] = -magnitude
    key = np.zeros_like(query)
    key[0, 0, 0, :2] = 1
    values = np.ones_like(query)
    values[:, :, 0] = 2
    mask = np.array([[[[True, True], [True, False]]]])
    valid = np.ones((1, 1, 2, 1), dtype=np.bool_)
    with np.errstate(over="raise", invalid="raise"):
        actual = _attention(
            _Network(ArrayNetwork(trt)),
            SimpleNamespace(head_dim=64),
            query,
            key,
            values,
            (mask, valid),
        )
    np.testing.assert_array_equal(actual, np.full_like(values, 2))
