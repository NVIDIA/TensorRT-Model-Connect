# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from families.hgnet_v2.network import fold_batch_norm


def test_zero_variance_uses_pytorch_epsilon_and_fp32_constants():
    # The normalized channel reaches 1e5 before offset subtraction. Intermediate
    # FP16 arithmetic would overflow even though the folded result is finite.
    kernel = np.full((1, 1, 1, 1), 0.5, dtype=np.float32)
    gamma = np.array([320], dtype=np.float32)
    beta = np.array([0.125], dtype=np.float32)
    mean = np.array([0.5], dtype=np.float32)
    variance = np.array([0], dtype=np.float32)
    weight, bias = fold_batch_norm(kernel, gamma, beta, mean, variance)
    assert weight.dtype == bias.dtype == np.float32
    assert weight.item() == pytest.approx(160 / np.sqrt(1e-5), rel=1e-7)
    assert (weight.item() + bias.item()) == pytest.approx(0.125, abs=0.001)


def test_rejects_negative_running_variance():
    kernel = np.ones((1, 1, 1, 1), dtype=np.float32)
    gamma, beta, mean, variance = (np.array([value], np.float32) for value in (1, 0, 0, -1e-6))
    with pytest.raises(ValueError, match="nonnegative variance"):
        fold_batch_norm(kernel, gamma, beta, mean, variance)
