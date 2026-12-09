# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import numpy as np
import pytest

from families.x_clip.graph import Graph


class ArrayOperations:
    """Evaluate the small graph used for embedding normalization on the host."""

    @staticmethod
    def _layer(value):
        return SimpleNamespace(get_output=lambda index: value)

    def add_unary(self, value, mode):
        operation = {"ABS": np.abs, "SQRT": np.sqrt}[mode.name]
        return self._layer(operation(value))

    def add_reduce(self, value, mode, axes, keep_dims):
        operation = {"MAX": np.max, "SUM": np.sum}[mode.name]
        return self._layer(operation(value, axis=axes.bit_length() - 1, keepdims=keep_dims))

    def add_elementwise(self, left, right, mode):
        operation = {"PROD": np.multiply, "DIV": np.divide}[mode.name]
        return self._layer(operation(left, right))


@pytest.mark.parametrize("scale", [1e20, 1e-24])
def test_embedding_norm_scales_before_squaring(scale):
    direction = np.array([[[3, -4]]], dtype=np.float32) * np.float32(scale)
    with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
        normalized = Graph(ArrayOperations(), {}).unit_vector(direction)
    assert normalized.dtype == np.float32
    np.testing.assert_allclose(normalized, [[[0.6, -0.8]]], rtol=0, atol=1e-7)
