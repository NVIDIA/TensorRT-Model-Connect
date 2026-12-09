# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ml_dtypes
import numpy as np

from families.qwen4_moe_fp8.fp8 import round_activation_blocks


def test_activation_scale_is_independent_in_each_token_and_block():
    values = np.zeros((2, 256), dtype=np.float32)
    values[0, [0, 1, 128, 129]] = [448.0, 1.06, 44800.0, 106.0]
    values[1, [0, 1, 128, 129]] = [224.0, -0.53, 0.448, 0.00106]
    output = round_activation_blocks(values)
    assert output.shape == values.shape
    np.testing.assert_allclose(output[:, [1, 129]], [[1.0, 100.0], [-0.5, 0.001]], atol=1e-9)
    np.testing.assert_allclose(output[:, [0, 128]], values[:, [0, 128]], rtol=1e-6)


def test_activation_quantization_preserves_finite_bfloat16_large_values_and_zero_blocks():
    values = np.zeros((2, 128), dtype=ml_dtypes.bfloat16)
    values[1, :3] = [float(2**100), -float(2**97), float(2**96)]
    output = round_activation_blocks(values)
    assert output.dtype == np.float32
    assert np.isfinite(output).all()
    np.testing.assert_allclose(output[1, :3], values[1, :3].astype(np.float32), rtol=1e-6)
    np.testing.assert_array_equal(output[0], 0.0)


def test_activation_quantization_rounds_midpoints_to_even_fp8():
    values = np.zeros((1, 128), dtype=np.float32)
    values[0, :5] = [448, 1.0625, 1.1875, -1.0625, -1.1875]
    np.testing.assert_array_equal(round_activation_blocks(values)[0, :5], [448, 1, 1.25, -1, -1.25])
