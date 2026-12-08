# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""E4M3 block scaling shared by the native graph and its CPU checks."""

import ml_dtypes
import numpy as np


BLOCK_SIZE = 128
E4M3_MAX = 448.0
MIN_SCALE = float(np.finfo(np.float32).tiny)
E4M3 = np.dtype(ml_dtypes.float8_e4m3fn)


def round_activation_blocks(inputs):
    """Emulate FP8 activation quantization and rescaling with FP32 intermediates."""
    values = np.asarray(inputs, dtype=np.float32)
    blocks = values.reshape(*values.shape[:-1], values.shape[-1] // BLOCK_SIZE, BLOCK_SIZE)
    scale = np.maximum(np.max(np.abs(blocks), axis=-1, keepdims=True) / E4M3_MAX, MIN_SCALE)
    normalized = np.clip(blocks / scale, -E4M3_MAX, E4M3_MAX)
    return (normalized.astype(E4M3).astype(np.float32) * scale).reshape(values.shape)


def activation_midpoints():
    """Return exact binary32 transition points and the even code at each tie."""
    magnitudes = np.arange(127, dtype=np.uint8).view(E4M3).astype(np.float32)
    upper_codes = np.arange(1, 127, dtype=np.int32)
    midpoints = np.concatenate((np.zeros(1, np.float32), (magnitudes[1:] + magnitudes[:-1]) * 0.5))
    ties_go_up = np.concatenate((np.zeros(1, np.bool_), upper_codes % 2 == 0))
    return magnitudes, midpoints, ties_go_up
