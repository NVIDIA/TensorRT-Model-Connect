# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fixed-shape grouped causal attention for CWM bring-up."""

from collections.abc import Sequence

import numpy as np
import tensorrt as trt


def layer_windows(
    count: int, sliding_window: int, layer_types: Sequence[str] | None = None
) -> tuple[int | None, ...]:
    """Return the per-layer window, with None denoting full attention."""
    if count <= 0 or sliding_window <= 0:
        raise ValueError("CWM layer count and sliding window must be positive")
    if layer_types is None:
        return tuple(None if index % 4 == 0 else sliding_window for index in range(count))
    if len(layer_types) != count:
        raise ValueError("CWM requires an attention type for each decoder layer")
    windows = {"full_attention": None, "sliding_attention": sliding_window}
    if any(layer_type not in windows for layer_type in layer_types):
        raise ValueError("Unsupported CWM attention layer type")
    return tuple(windows[layer_type] for layer_type in layer_types)


def add_causal_attention(network, query, key, value, *, query_start: int, window: int | None):
    """Lower FP32 prefill or decode over a contiguous active KV prefix."""
    batch, heads, query_length, width = query.shape
    kv_batch, kv_heads, kv_length, kv_width = key.shape
    if (
        min(batch, heads, query_length, width, kv_heads, kv_length) <= 0
        or batch != kv_batch
        or width != kv_width
        or heads % kv_heads
        or tuple(key.shape) != tuple(value.shape)
        or any(tensor.dtype != trt.float32 for tensor in (query, key, value))
        or query_start < 0
        or query_start + query_length > kv_length
        or (window is not None and window <= 0)
    ):
        raise ValueError("Invalid CWM attention tensors or KV range")

    queries = np.arange(query_start, query_start + query_length)[:, None]
    distances = queries - np.arange(kv_length)[None, :]
    valid = distances >= 0
    if window is not None:
        valid &= distances < window
    mask = np.where(valid, np.float32(0), np.float32(-1e30)).reshape(1, 1, 1, query_length, kv_length)
    mask_tensor = network.add_constant(mask.shape, mask).get_output(0)

    query_grouped = network.add_shuffle(query)
    query_grouped.reshape_dims = (batch, kv_heads, heads // kv_heads, query_length, width)
    key_grouped = network.add_shuffle(key)
    key_grouped.reshape_dims = (batch, kv_heads, 1, kv_length, width)
    value_grouped = network.add_shuffle(value)
    value_grouped.reshape_dims = key_grouped.reshape_dims

    normal, transpose = trt.MatrixOperation.NONE, trt.MatrixOperation.TRANSPOSE
    scores = network.add_matrix_multiply(query_grouped.get_output(0), normal, key_grouped.get_output(0), transpose)
    scale = np.full((1, 1, 1, 1, 1), width**-0.5, dtype=np.float32)
    scale_tensor = network.add_constant(scale.shape, scale).get_output(0)
    scaled = network.add_elementwise(scores.get_output(0), scale_tensor, trt.ElementWiseOperation.PROD)
    masked = network.add_elementwise(scaled.get_output(0), mask_tensor, trt.ElementWiseOperation.SUM)
    softmax = network.add_softmax(masked.get_output(0))
    softmax.axes = 1 << 4
    context = network.add_matrix_multiply(softmax.get_output(0), normal, value_grouped.get_output(0), normal)
    output = network.add_shuffle(context.get_output(0))
    output.reshape_dims = (batch, heads, query_length, width)
    return output.get_output(0)
