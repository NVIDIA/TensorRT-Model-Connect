# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed TensorRT graph helpers for I-JEPA (FP32 and fp16 compute)."""

from __future__ import annotations

import math

import numpy as np
import tensorrt as trt


_NUMPY_DTYPES = {trt.float32: np.float32, trt.float16: np.float16}


def output(layer):
    if layer is None:
        raise RuntimeError("TensorRT rejected an I-JEPA layer")
    tensor = layer.get_output(0)
    if tensor.dtype not in _NUMPY_DTYPES:
        raise RuntimeError(
            f"I-JEPA intermediate tensors must be float32 or fp16, got {tensor.dtype}"
        )
    return tensor


def add_constant(network, shape: tuple[int, ...], values, dtype=trt.float32) -> trt.ITensor:
    data = np.ascontiguousarray(np.asarray(values, dtype=_NUMPY_DTYPES[dtype]).reshape(shape))
    return output(network.add_constant(shape, data))


def add_cast(network, inp, dtype):
    """Cast ``inp`` to ``dtype``; a no-op when it already has that type."""
    if inp.dtype == dtype:
        return inp
    return output(network.add_cast(inp, dtype))


def add_sum(network, left, right):
    return output(network.add_elementwise(left, right, trt.ElementWiseOperation.SUM))


def add_conv2d(network, inp, weight, bias=None, *, stride: tuple[int, int]):
    kernel = np.ascontiguousarray(np.asarray(weight, dtype=np.float32))
    out_channels, _, kernel_h, kernel_w = kernel.shape
    bias_weights = (
        trt.Weights(np.ascontiguousarray(np.asarray(bias, dtype=np.float32)))
        if bias is not None
        else trt.Weights()
    )
    layer = network.add_convolution_nd(
        inp,
        int(out_channels),
        (int(kernel_h), int(kernel_w)),
        trt.Weights(kernel),
        bias_weights,
    )
    if layer is None:
        raise RuntimeError("TensorRT rejected I-JEPA patch convolution")
    layer.stride_nd = (int(stride[0]), int(stride[1]))
    return output(layer)


def add_layer_norm(network, inp, gamma, beta, eps: float):
    """Exact FP32 LayerNorm over the last axis."""
    rank = len(inp.shape)
    axis = rank - 1
    width = int(inp.shape[-1])
    mean = output(network.add_reduce(inp, trt.ReduceOperation.AVG, 1 << axis, True))
    centered = output(network.add_elementwise(inp, mean, trt.ElementWiseOperation.SUB))
    squared = output(network.add_elementwise(centered, centered, trt.ElementWiseOperation.PROD))
    variance = output(network.add_reduce(squared, trt.ReduceOperation.AVG, 1 << axis, True))
    epsilon = add_constant(network, (1,) * rank, np.full((1,), eps, dtype=np.float32))
    shifted = output(network.add_elementwise(variance, epsilon, trt.ElementWiseOperation.SUM))
    stddev = output(network.add_unary(shifted, trt.UnaryOperation.SQRT))
    normed = output(network.add_elementwise(centered, stddev, trt.ElementWiseOperation.DIV))
    param_shape = (1,) * (rank - 1) + (width,)
    scaled = output(
        network.add_elementwise(
            normed, add_constant(network, param_shape, gamma), trt.ElementWiseOperation.PROD
        )
    )
    return output(
        network.add_elementwise(
            scaled, add_constant(network, param_shape, beta), trt.ElementWiseOperation.SUM
        )
    )


def add_linear(network, inp, weight, bias=None):
    """y = x @ W^T + b in the input's type (FP32 or fp16), matching torch.nn.Linear."""
    rank = len(inp.shape)
    kernel = np.ascontiguousarray(np.asarray(weight, dtype=np.float32))
    weight_shape = (1,) * (rank - 2) + tuple(kernel.shape)
    weight_const = add_constant(network, weight_shape, kernel, inp.dtype)
    out = output(
        network.add_matrix_multiply(
            inp, trt.MatrixOperation.NONE, weight_const, trt.MatrixOperation.TRANSPOSE
        )
    )
    if bias is None:
        return out
    return add_bias(network, out, bias)


def add_bias(network, inp, bias):
    """inp + bias over the last axis, in the input's type."""
    rank = len(inp.shape)
    bias_shape = (1,) * (rank - 1) + (int(np.asarray(bias).shape[0]),)
    bias_const = add_constant(network, bias_shape, bias, inp.dtype)
    return output(network.add_elementwise(inp, bias_const, trt.ElementWiseOperation.SUM))


def add_gelu(network, inp):
    """Exact error-function GELU: 0.5 * x * (1 + erf(x / sqrt(2))).

    Always computed in FP32 and cast back to the input type. With GELU in fp16 the fp16
    engine's mean token cosine against FP32 dropped to 0.995 on B300 (0.9993 with FP32 GELU).
    """
    dtype = inp.dtype
    x = add_cast(network, inp, trt.float32)
    ones = (1,) * len(x.shape)
    inv_sqrt2 = add_constant(network, ones, [1.0 / math.sqrt(2.0)])
    one = add_constant(network, ones, [1.0])
    half = add_constant(network, ones, [0.5])

    scaled = output(network.add_elementwise(x, inv_sqrt2, trt.ElementWiseOperation.PROD))
    erf = output(network.add_unary(scaled, trt.UnaryOperation.ERF))
    gate = output(network.add_elementwise(one, erf, trt.ElementWiseOperation.SUM))
    half_x = output(network.add_elementwise(half, x, trt.ElementWiseOperation.PROD))
    gelu = output(network.add_elementwise(half_x, gate, trt.ElementWiseOperation.PROD))
    return add_cast(network, gelu, dtype)


def add_attention(network, query, key, value, *, num_heads: int, head_dim: int):
    """Bidirectional multi-head self-attention over [seq, hidden_size] in the inputs' type.

    Query is scaled by head_dim**-0.5 before the dot product so large-magnitude
    activations do not overflow the score accumulation before scaling.
    """
    seq = int(query.shape[0])
    width = num_heads * head_dim

    def to_heads(tensor):
        shuffle = network.add_shuffle(tensor)
        if shuffle is None:
            raise RuntimeError("TensorRT rejected I-JEPA attention head reshape")
        shuffle.reshape_dims = (1, seq, num_heads, head_dim)
        shuffle.second_transpose = (0, 2, 1, 3)
        return output(shuffle)

    scale = add_constant(network, (1, 1, 1, 1), [head_dim**-0.5], query.dtype)
    q_heads = output(
        network.add_elementwise(to_heads(query), scale, trt.ElementWiseOperation.PROD)
    )
    k_heads = to_heads(key)
    v_heads = to_heads(value)

    scores = output(
        network.add_matrix_multiply(
            q_heads, trt.MatrixOperation.NONE, k_heads, trt.MatrixOperation.TRANSPOSE
        )
    )
    softmax = network.add_softmax(scores)
    if softmax is None:
        raise RuntimeError("TensorRT rejected I-JEPA attention softmax")
    softmax.axes = 1 << 3
    attn_weights = output(softmax)

    context = output(
        network.add_matrix_multiply(
            attn_weights, trt.MatrixOperation.NONE, v_heads, trt.MatrixOperation.NONE
        )
    )
    back = network.add_shuffle(context)
    if back is None:
        raise RuntimeError("TensorRT rejected I-JEPA attention output reshape")
    back.first_transpose = (0, 2, 1, 3)
    back.reshape_dims = (seq, width)
    return output(back)
