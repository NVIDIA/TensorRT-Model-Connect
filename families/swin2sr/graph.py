# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Family-owned strongly typed TensorRT graph operations.

Constants take the type of the tensor they combine with, so one set of operations
builds the fp16 (default) and the FP32 graph.
"""

from __future__ import annotations

import numpy as np
import tensorrt as trt


def _checked(layer, what: str):
    if layer is None:
        raise RuntimeError(f"TensorRT rejected the Swin2SR {what}")
    return layer


_NUMPY_TYPES = {trt.float32: np.float32, trt.float16: np.float16}
# trt.Weights keeps a raw pointer, so cast arrays must outlive the engine build.
_keep_alive: list[np.ndarray] = []


def numpy_type(tensor):
    """The NumPy type of a constant that combines with ``tensor``."""
    return _NUMPY_TYPES[tensor.dtype]


def release_constants() -> None:
    """Drop the constant buffers once the engine is built."""
    _keep_alive.clear()


def _array(values, dtype):
    data = np.ascontiguousarray(np.asarray(values, dtype=dtype))
    _keep_alive.append(data)
    return data


def constant(network, values, dtype=np.float32):
    """Store a constant in ``dtype`` (FP32 unless given)."""
    data = _array(values, dtype)
    return _checked(network.add_constant(data.shape, trt.Weights(data)), "constant").get_output(0)


def scalar(network, value: float, rank: int, dtype=np.float32):
    return constant(network, np.full((1,) * rank, value), dtype)


def cast(network, tensor, dtype):
    if tensor.dtype == dtype:
        return tensor
    return _checked(network.add_cast(tensor, dtype), "cast").get_output(0)


def elementwise(network, left, right, operation):
    return _checked(network.add_elementwise(left, right, operation), "elementwise").get_output(0)


def add(network, left, right):
    return elementwise(network, left, right, trt.ElementWiseOperation.SUM)


def multiply(network, left, right):
    return elementwise(network, left, right, trt.ElementWiseOperation.PROD)


def reshape(network, tensor, shape):
    layer = _checked(network.add_shuffle(tensor), "reshape")
    layer.reshape_dims = trt.Dims(tuple(int(value) for value in shape))
    return layer.get_output(0)


def permute(network, tensor, first, permutation, second):
    """One shuffle: an optional reshape, a transpose, then an optional second reshape."""
    layer = _checked(network.add_shuffle(tensor), "shuffle")
    if first is not None:
        layer.reshape_dims = trt.Dims(tuple(int(value) for value in first))
    layer.second_transpose = trt.Permutation(permutation)
    output = layer.get_output(0)
    return reshape(network, output, second) if second is not None else output


def slice_axis(network, tensor, axis: int, start: int, size: int):
    shape = [int(value) for value in tensor.shape]
    starts, sizes = [0] * len(shape), list(shape)
    starts[axis], sizes[axis] = start, size
    layer = network.add_slice(tensor, trt.Dims(starts), trt.Dims(sizes), trt.Dims([1] * len(shape)))
    return _checked(layer, "slice").get_output(0)


def roll(network, tensor, shifts: tuple[int, int], axes: tuple[int, int]):
    """``torch.roll`` along two axes, built from slices and concatenations.

    A positive shift moves elements towards higher indices, so the split point
    is measured from the end. The opposite sign still builds a tensor of the
    right shape, just the wrong one.
    """
    for shift, axis in zip(shifts, axes):
        extent = int(tensor.shape[axis])
        offset = (-shift) % extent
        if offset == 0:
            continue
        pieces = [
            slice_axis(network, tensor, axis, offset, extent - offset),
            slice_axis(network, tensor, axis, 0, offset),
        ]
        layer = _checked(network.add_concatenation(pieces), "roll")
        layer.axis = axis
        tensor = layer.get_output(0)
    return tensor


def linear(network, tensor, weight, bias):
    """``tensor @ weight.T + bias``, matching ``torch.nn.Linear``'s weight layout."""
    rank = len(tensor.shape)
    matrix = np.asarray(weight).T
    dtype = numpy_type(tensor)
    values = constant(network, matrix.reshape((1,) * (rank - 2) + matrix.shape), dtype)
    product = network.add_matrix_multiply(
        tensor, trt.MatrixOperation.NONE, values, trt.MatrixOperation.NONE
    )
    output = _checked(product, "matmul").get_output(0)
    if bias is None:
        return output
    bias = np.asarray(bias).reshape((1,) * (rank - 1) + (-1,))
    return add(network, output, constant(network, bias, dtype))


def layer_norm(network, tensor, gamma, beta, *, epsilon: float):
    """LayerNorm over the last axis."""
    rank = len(tensor.shape)
    shape = (1,) * (rank - 1) + (int(np.asarray(gamma).shape[0]),)
    dtype = numpy_type(tensor)
    scale = constant(network, np.asarray(gamma).reshape(shape), dtype)
    shift = constant(network, np.asarray(beta).reshape(shape), dtype)
    layer = _checked(
        network.add_normalization_v2(tensor, scale, shift, 1 << (rank - 1)), "layer norm"
    )
    layer.epsilon = float(epsilon)
    return layer.get_output(0)


def l2_normalize(network, tensor, *, epsilon: float):
    """``torch.nn.functional.normalize(x, dim=-1)``: ``x / max(|x|, eps)``."""
    rank = len(tensor.shape)
    square = multiply(network, tensor, tensor)
    total = _checked(
        network.add_reduce(square, trt.ReduceOperation.SUM, 1 << (rank - 1), True), "norm sum"
    ).get_output(0)
    length = _checked(network.add_unary(total, trt.UnaryOperation.SQRT), "norm sqrt").get_output(0)
    length = elementwise(
        network,
        length,
        scalar(network, epsilon, rank, numpy_type(tensor)),
        trt.ElementWiseOperation.MAX,
    )
    return elementwise(network, tensor, length, trt.ElementWiseOperation.DIV)


def gelu(network, tensor):
    """The exact error-function GELU, ``0.5 * x * (1 + erf(x / sqrt(2)))``.

    ``hidden_act: gelu`` names this form in the reference. It is spelled out
    rather than left to a GELU implementation with the tanh approximation.
    """
    rank, dtype = len(tensor.shape), numpy_type(tensor)
    scaled = multiply(network, tensor, scalar(network, 1.0 / np.sqrt(2.0), rank, dtype))
    error = _checked(network.add_unary(scaled, trt.UnaryOperation.ERF), "erf").get_output(0)
    gate = add(network, error, scalar(network, 1.0, rank, dtype))
    half = multiply(network, tensor, scalar(network, 0.5, rank, dtype))
    return multiply(network, half, gate)


def convolution(network, tensor, weights, prefix: str):
    dtype = numpy_type(tensor)
    kernel, bias = (_array(weights[f"{prefix}.{name}"], dtype) for name in ("weight", "bias"))
    layer = _checked(
        network.add_convolution_nd(
            tensor, kernel.shape[0], kernel.shape[2:], trt.Weights(kernel), trt.Weights(bias)
        ),
        f"{prefix} convolution",
    )
    layer.padding_nd = tuple(size // 2 for size in kernel.shape[2:])
    return layer.get_output(0)


def pixel_shuffle_x2(network, tensor, height: int, width: int):
    channels = int(tensor.shape[1]) // 4
    return permute(
        network,
        tensor,
        (1, channels, 2, 2, height, width),
        (0, 1, 4, 2, 5, 3),
        (1, channels, height * 2, width * 2),
    )


def attention(network, query, key, value, bias, mask):
    scores = _checked(
        network.add_matrix_multiply(
            query, trt.MatrixOperation.NONE, key, trt.MatrixOperation.TRANSPOSE
        ),
        "QK product",
    )
    logits = add(network, scores.get_output(0), bias)
    if mask is not None:
        logits = add(network, logits, mask)
    softmax = _checked(network.add_softmax(logits), "window softmax")
    softmax.axes = 1 << (len(logits.shape) - 1)
    output = network.add_matrix_multiply(
        softmax.get_output(0), trt.MatrixOperation.NONE, value, trt.MatrixOperation.NONE
    )
    return _checked(output, "attention context").get_output(0)
