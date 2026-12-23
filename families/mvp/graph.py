# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Family-owned fp16 or fp32 graph operations for the MVP encoder."""

from __future__ import annotations

import numpy as np
import tensorrt as trt


# Network id -> host arrays behind its constants. TensorRT reads constant weights when the
# engine is built, so a converted (for example fp16) copy must outlive the build.
_RETAINED: dict[int, list] = {}


def retain(network, data):
    """Keep ``data`` alive until ``release(network)``; return it."""
    _RETAINED.setdefault(id(network), []).append(data)
    return data


def release(network):
    """Drop the host arrays kept for ``network`` once its engine is built."""
    _RETAINED.pop(id(network), None)


def add_constant(network, shape, values, dtype=np.float32):
    data = retain(network, np.ascontiguousarray(np.asarray(values, dtype=dtype).reshape(shape)))
    return network.add_constant(shape, data).get_output(0)


def add_sum(network, left, right):
    return network.add_elementwise(left, right, trt.ElementWiseOperation.SUM).get_output(0)


def _as_float32(network, tensor):
    """Cast to fp32 for a reduction's statistics, and remember the way back."""
    if tensor.dtype == trt.float32:
        return tensor, None
    return network.add_cast(tensor, trt.float32).get_output(0), tensor.dtype


def _restore_dtype(network, tensor, original):
    if original is None:
        return tensor
    return network.add_cast(tensor, original).get_output(0)


def add_layer_norm(network, inp, gamma, beta, eps):
    source, original = _as_float32(network, inp)
    axis = len(inp.shape) - 1
    mean = network.add_reduce(source, trt.ReduceOperation.AVG, 1 << axis, True).get_output(0)
    centred = network.add_elementwise(source, mean, trt.ElementWiseOperation.SUB).get_output(0)
    square = network.add_elementwise(centred, centred, trt.ElementWiseOperation.PROD).get_output(0)
    variance = network.add_reduce(square, trt.ReduceOperation.AVG, 1 << axis, True).get_output(0)
    width = int(inp.shape[-1])
    epsilon = add_constant(network, tuple([1] * len(inp.shape)), np.full((1,), eps))
    shifted = network.add_elementwise(variance, epsilon, trt.ElementWiseOperation.SUM).get_output(0)
    deviation = network.add_unary(shifted, trt.UnaryOperation.SQRT).get_output(0)
    normed = network.add_elementwise(centred, deviation, trt.ElementWiseOperation.DIV).get_output(0)
    shape = tuple([1] * (len(inp.shape) - 1) + [width])
    scaled = network.add_elementwise(
        normed, add_constant(network, shape, gamma), trt.ElementWiseOperation.PROD
    ).get_output(0)
    affine = network.add_elementwise(
        scaled, add_constant(network, shape, beta), trt.ElementWiseOperation.SUM
    ).get_output(0)
    return _restore_dtype(network, affine, original)


def add_linear(network, inp, weight, bias=None, dtype=np.float32, *, matmul=None):
    """y = x @ W^T + b, matching torch.nn.Linear's weight layout.

    ``matmul`` (``(network, input) -> output``) replaces the matrix product, which is how
    a quantized projection takes its place; the bias is added the same way either way.
    """
    rank = len(inp.shape)
    if matmul is not None:
        out = matmul(network, inp)
    else:
        weight = np.ascontiguousarray(np.asarray(weight, dtype=dtype))
        shape = (1,) * (rank - 2) + tuple(weight.shape)
        constant = add_constant(network, shape, weight.reshape(shape), dtype=dtype)
        out = network.add_matrix_multiply(
            inp, trt.MatrixOperation.NONE, constant, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
    if bias is None:
        return out
    bias_shape = (1,) * (rank - 1) + (-1,)
    bias = np.asarray(bias, dtype=dtype).reshape(bias_shape)
    return network.add_elementwise(
        out, add_constant(network, bias.shape, bias, dtype=dtype), trt.ElementWiseOperation.SUM
    ).get_output(0)


def add_conv2d(network, inp, weight, bias=None, stride=(1, 1), dtype=np.float32):
    weight = np.ascontiguousarray(np.asarray(weight, dtype=dtype))
    out_channels, _, kernel_h, kernel_w = weight.shape
    layer = network.add_convolution_nd(
        inp,
        int(out_channels),
        (int(kernel_h), int(kernel_w)),
        trt.Weights(weight),
        trt.Weights(np.ascontiguousarray(np.asarray(bias, dtype=dtype)))
        if bias is not None
        else trt.Weights(),
    )
    layer.stride_nd = tuple(int(v) for v in stride)
    return layer.get_output(0)


def add_gelu(network, inp, dtype=np.float32):
    """``0.5 * x * (1 + erf(x / sqrt(2)))``.

    This checkpoint sets ``activation_function: gelu``, which in the reference is the
    exact error-function form. The tanh approximation agrees with it to about
    1e-3 - close enough to survive a cosine and wrong enough to move the
    features - so the form is spelled out here rather than delegated to
    TensorRT's GELU activation, which is free to pick either.
    """
    rank = len(inp.shape)
    ones = tuple([1] * rank)

    def constant(value):
        return add_constant(network, ones, np.full((1,), value), dtype=dtype)

    def prod(left, right):
        return network.add_elementwise(left, right, trt.ElementWiseOperation.PROD).get_output(0)

    scaled = prod(inp, constant(1.0 / np.sqrt(2.0)))
    erf = network.add_unary(scaled, trt.UnaryOperation.ERF).get_output(0)
    gate = network.add_elementwise(constant(1.0), erf, trt.ElementWiseOperation.SUM).get_output(0)
    return prod(prod(constant(0.5), inp), gate)
