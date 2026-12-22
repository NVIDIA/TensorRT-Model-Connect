# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from families.hgnet_v2.network import _Graph, build_plan, fold_batch_norm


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


def test_fp16_build_rejects_folded_weights_beyond_fp16():
    name = "embedder.stem4"
    weights = {
        f"{name}.convolution.weight": np.full((1, 1, 1, 1), 0.5, dtype=np.float32),
        f"{name}.normalization.weight": np.array([640], dtype=np.float32),
        f"{name}.normalization.bias": np.array([0], dtype=np.float32),
        f"{name}.normalization.running_mean": np.array([0], dtype=np.float32),
        f"{name}.normalization.running_var": np.array([0], dtype=np.float32),
    }

    class Input:
        shape = (1, 1, 4, 4)

    # The folded weight is 0.5 * 640 / sqrt(1e-5), about 1.0e5: finite in FP32, not in FP16.
    graph = _Graph(None, None, weights, np.float16)
    with pytest.raises(ValueError, match="overflow FP16"):
        graph.conv(Input(), name, 1, 1)


def test_build_plan_rejects_other_precisions():
    with pytest.raises(ValueError, match="fp16 or fp32"):
        build_plan("model.safetensors", precision="bf16")
