# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare FP32 convolution constants from the published safetensors."""

import numpy as np


def fold_batch_norm(kernel, scale, bias, mean, variance):
    if np.any(variance < 0):
        raise ValueError("batch normalization variance must be nonnegative")
    gain = scale / np.sqrt(variance + np.float32(1e-5))
    return kernel * gain[:, None, None, None], bias - mean * gain


def read_tensor(weights, name, shape):
    value = weights.get(name)
    if value is None or value.shape != shape or value.dtype != np.float32:
        raise ValueError(f"expected FP32 tensor {name} of shape {shape}")
    if not np.isfinite(value).all():
        raise ValueError(f"non-finite tensor {name}")
    return value


def _norm(weights, path, channels):
    names = ("weight", "bias", "running_mean", "running_var")
    return [read_tensor(weights, f"{path}.{name}", (channels,)) for name in names]


def normalized_conv(weights, path, shape):
    weight = read_tensor(weights, path + ".convolution.weight", shape)
    return fold_batch_norm(weight, *_norm(weights, path + ".normalization", shape[0]))


def rep_conv(weights, path, shape, identity):
    channels, group_size, height, width = shape
    kernel, shift = normalized_conv(weights, path + ".conv_symmetric.0", shape)
    for index in range(1, 4):
        branch, bias = normalized_conv(weights, f"{path}.conv_symmetric.{index}", shape)
        kernel += branch
        shift += bias
    if height > 1:
        branch, bias = normalized_conv(
            weights, path + ".conv_small_symmetric", (channels, group_size, 1, 1)
        )
        kernel[:, :, height // 2, width // 2] += branch[:, :, 0, 0]
        shift += bias
    if identity:
        center = np.zeros(shape, dtype=np.float32)
        indices = np.arange(channels)
        center[indices, indices % group_size, height // 2, width // 2] = 1
        branch, bias = fold_batch_norm(center, *_norm(weights, path + ".identity", channels))
        kernel += branch
        shift += bias
    gain = read_tensor(weights, path + ".lab.scale", (1,))
    bias = read_tensor(weights, path + ".lab.bias", (1,))
    return kernel * gain, shift * gain + bias
