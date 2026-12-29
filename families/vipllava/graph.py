# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Family-owned graph operations for the VIP-LLaVA vision transformer."""

from __future__ import annotations

import numpy as np
import tensorrt as trt


def add_constant(network, shape, values, dtype=np.float32):
    """A constant of ``dtype``: a NumPy type, or a TensorRT type (bf16 is stored in fp32
    and cast)."""
    if isinstance(dtype, trt.DataType):
        storage = np.float16 if dtype == trt.float16 else np.float32
        output = add_constant(network, shape, values, storage)
        return output if output.dtype == dtype else network.add_cast(output, dtype).get_output(0)
    data = np.ascontiguousarray(np.asarray(values, dtype=dtype).reshape(shape))
    return network.add_constant(shape, data).get_output(0)


def add_cast(network, tensor, dtype):
    return tensor if tensor.dtype == dtype else network.add_cast(tensor, dtype).get_output(0)


def add_sum(network, left, right):
    return network.add_elementwise(left, right, trt.ElementWiseOperation.SUM).get_output(0)


def add_layer_norm(network, inp, gamma, beta, eps):
    """Normalize each token with FP32 statistics and a learned channel affine.

    Keep normalization as one semantic operation. Splitting its reductions and
    affine into separate elementwise nodes changes rounding when those nodes
    fuse with the following projections across this deep vision encoder.
    """
    axis = len(inp.shape) - 1
    shape = (1,) * axis + (int(inp.shape[-1]),)
    layer = network.add_normalization_v2(
        add_cast(network, inp, trt.float32),
        add_constant(network, shape, gamma),
        add_constant(network, shape, beta),
        1 << axis,
    )
    layer.epsilon = eps
    return add_cast(network, layer.get_output(0), inp.dtype)


def add_linear(network, inp, weight, bias=None, dtype=np.float32, *, matmul=None):
    """y = x @ W^T + b, matching torch.nn.Linear's weight layout.

    ``matmul`` (``(network, input) -> output``) replaces the matrix product, which is how
    a quantized projection takes its place; the bias is added the same way either way.
    """
    rank = len(inp.shape)
    if matmul is not None:
        out = matmul(network, inp)
    else:
        weight = np.ascontiguousarray(np.asarray(weight, dtype=np.float32))
        shape = (1,) * (rank - 2) + tuple(weight.shape)
        constant = add_constant(network, shape, weight.reshape(shape), dtype=dtype)
        out = network.add_matrix_multiply(
            inp, trt.MatrixOperation.NONE, constant, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
    if bias is None:
        return out
    bias_shape = (1,) * (rank - 1) + (-1,)
    bias = np.asarray(bias, dtype=np.float32).reshape(bias_shape)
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

    This checkpoint sets ``hidden_act: gelu``, which in the reference is the
    exact error-function form. The tanh approximation agrees with it to about
    1e-3 - close enough to survive a cosine and wrong enough to move the
    features - so the form is spelled out here rather than delegated to
    TensorRT's GELU activation, which is free to pick either.
    """
    rank = len(inp.shape)
    ones = tuple([1] * rank)
    source = add_cast(network, inp, trt.float32)

    def constant(value):
        return add_constant(network, ones, np.full((1,), value), dtype=dtype)

    def prod(left, right):
        return network.add_elementwise(left, right, trt.ElementWiseOperation.PROD).get_output(0)

    scaled = prod(source, constant(1.0 / np.sqrt(2.0)))
    erf = network.add_unary(scaled, trt.UnaryOperation.ERF).get_output(0)
    gate = network.add_elementwise(constant(1.0), erf, trt.ElementWiseOperation.SUM).get_output(0)
    return add_cast(network, prod(prod(constant(0.5), source), gate), inp.dtype)
