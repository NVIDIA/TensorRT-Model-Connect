# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed TensorRT graph helpers for C-RADIO.

Every helper works in the type of its input tensor: float32, or float16 for the
fp16 build. Layer-norm statistics are always taken in float32.
"""

from __future__ import annotations

import math
from contextlib import contextmanager

import numpy as np
import tensorrt as trt


WORK_TYPES = {trt.float32: np.float32, trt.float16: np.float16}

# TensorRT keeps only a pointer to constant data until the engine is built, and an fp16
# copy of a float32 checkpoint tensor has no other owner. build_engine holds them here.
_BUFFERS: list[np.ndarray] = []


@contextmanager
def constant_buffers():
    """Keep the host buffers of every constant alive while the engine is built."""
    _BUFFERS.clear()
    try:
        yield
    finally:
        _BUFFERS.clear()


def output(layer):
    if layer is None:
        raise RuntimeError("TensorRT rejected an C-RADIO layer")
    tensor = layer.get_output(0)
    if tensor.dtype not in WORK_TYPES:
        raise RuntimeError(
            f"C-RADIO intermediate tensors must be float32 or float16, got {tensor.dtype}"
        )
    return tensor


def numpy_type(tensor) -> type:
    """The numpy type of constants that combine with ``tensor``."""
    return WORK_TYPES[tensor.dtype]


def add_constant(network, shape: tuple[int, ...], values, dtype=np.float32) -> trt.ITensor:
    data = np.ascontiguousarray(np.asarray(values, dtype=dtype).reshape(shape))
    _BUFFERS.append(data)
    return output(network.add_constant(shape, data))


def add_cast(network, tensor, dtype: trt.DataType):
    """``tensor`` in ``dtype``; no layer when it already is."""
    if tensor.dtype == dtype:
        return tensor
    return output(network.add_cast(tensor, dtype))


def add_sum(network, left, right):
    return output(network.add_elementwise(left, right, trt.ElementWiseOperation.SUM))


def add_conv2d(network, inp, weight, *, stride: tuple[int, int]):
    kernel = np.ascontiguousarray(np.asarray(weight, dtype=np.float32))
    _BUFFERS.append(kernel)
    out_channels, _, kernel_h, kernel_w = kernel.shape
    layer = network.add_convolution_nd(
        inp,
        int(out_channels),
        (int(kernel_h), int(kernel_w)),
        trt.Weights(kernel),
        trt.Weights(),
    )
    if layer is None:
        raise RuntimeError("TensorRT rejected C-RADIO patch convolution")
    layer.stride_nd = (int(stride[0]), int(stride[1]))
    return output(layer)


def add_layer_norm(network, inp, gamma, beta, eps: float):
    """LayerNorm over the last axis, computed in float32 and returned in the input type."""
    original = inp.dtype
    inp = add_cast(network, inp, trt.float32)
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
    affine = output(
        network.add_elementwise(
            scaled, add_constant(network, param_shape, beta), trt.ElementWiseOperation.SUM
        )
    )
    return add_cast(network, affine, original)


def add_linear(network, inp, weight, bias=None, *, matmul=None):
    """y = x @ W^T + b in the input type, matching torch.nn.Linear.

    ``matmul`` (``(network, input) -> output``) replaces the matrix product; this is
    how an FP8 projection takes its place. The bias is added the same way either way.
    """
    rank = len(inp.shape)
    dtype = numpy_type(inp)
    if matmul is not None:
        out = output_tensor(matmul(network, inp))
    else:
        kernel = np.ascontiguousarray(np.asarray(weight, dtype=dtype))
        weight_shape = (1,) * (rank - 2) + tuple(kernel.shape)
        weight_const = add_constant(network, weight_shape, kernel, dtype)
        out = output(
            network.add_matrix_multiply(
                inp, trt.MatrixOperation.NONE, weight_const, trt.MatrixOperation.TRANSPOSE
            )
        )
    if bias is None:
        return out
    bias = np.asarray(bias)
    bias_shape = (1,) * (rank - 1) + (int(bias.shape[0]),)
    bias_const = add_constant(network, bias_shape, bias, dtype)
    return output(network.add_elementwise(out, bias_const, trt.ElementWiseOperation.SUM))


def output_tensor(tensor):
    """Check a tensor made outside these helpers the way ``output`` checks a layer."""
    if tensor is None or tensor.dtype not in WORK_TYPES:
        raise RuntimeError("TensorRT rejected an C-RADIO projection")
    return tensor


def add_gelu(network, inp):
    """Exact error-function GELU: 0.5 * x * (1 + erf(x / sqrt(2)))."""
    ones = (1,) * len(inp.shape)
    dtype = numpy_type(inp)
    inv_sqrt2 = add_constant(network, ones, np.full((1,), 1.0 / math.sqrt(2.0)), dtype)
    one = add_constant(network, ones, np.full((1,), 1.0), dtype)
    half = add_constant(network, ones, np.full((1,), 0.5), dtype)

    scaled = output(network.add_elementwise(inp, inv_sqrt2, trt.ElementWiseOperation.PROD))
    erf = output(network.add_unary(scaled, trt.UnaryOperation.ERF))
    gate = output(network.add_elementwise(one, erf, trt.ElementWiseOperation.SUM))
    half_x = output(network.add_elementwise(half, inp, trt.ElementWiseOperation.PROD))
    return output(network.add_elementwise(half_x, gate, trt.ElementWiseOperation.PROD))


def add_attention(network, query, key, value, *, num_heads: int, head_dim: int):
    """Bidirectional multi-head self-attention over [seq, hidden_size] in the input type.

    Query is scaled by head_dim**-0.5 before the dot product so large-magnitude
    activations do not overflow the score accumulation before scaling.
    """
    seq = int(query.shape[0])
    width = num_heads * head_dim

    def to_heads(tensor):
        shuffle = network.add_shuffle(tensor)
        if shuffle is None:
            raise RuntimeError("TensorRT rejected C-RADIO attention head reshape")
        shuffle.reshape_dims = (1, seq, num_heads, head_dim)
        shuffle.second_transpose = (0, 2, 1, 3)
        return output(shuffle)

    scale = add_constant(network, (1, 1, 1, 1), np.full((1,), head_dim**-0.5), numpy_type(query))
    q_heads = output(network.add_elementwise(to_heads(query), scale, trt.ElementWiseOperation.PROD))
    k_heads = to_heads(key)
    v_heads = to_heads(value)

    scores = output(
        network.add_matrix_multiply(
            q_heads, trt.MatrixOperation.NONE, k_heads, trt.MatrixOperation.TRANSPOSE
        )
    )
    softmax = network.add_softmax(scores)
    if softmax is None:
        raise RuntimeError("TensorRT rejected C-RADIO attention softmax")
    softmax.axes = 1 << 3
    attn_weights = output(softmax)

    context = output(
        network.add_matrix_multiply(
            attn_weights, trt.MatrixOperation.NONE, v_heads, trt.MatrixOperation.NONE
        )
    )
    back = network.add_shuffle(context)
    if back is None:
        raise RuntimeError("TensorRT rejected C-RADIO attention output reshape")
    back.first_transpose = (0, 2, 1, 3)
    back.reshape_dims = (seq, width)
    return output(back)
