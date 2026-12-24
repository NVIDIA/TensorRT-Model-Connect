# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Graph operators for ConvNeXt V2 in the engine work precision (fp16 or FP32)."""

import numpy as np
import tensorrt as trt

SPATIAL_AXES = (1 << 2) | (1 << 3)
_NUMPY_TYPES = {trt.float32: np.float32, trt.float16: np.float16}


def output(layer, dtype=trt.float32):
    if layer is None:
        raise RuntimeError("TensorRT rejected a ConvNeXt V2 layer")
    tensor = layer.get_output(0)
    if tensor.dtype != dtype:
        raise RuntimeError(f"ConvNeXt V2 intermediate tensor must be {dtype}, got {tensor.dtype}")
    return tensor


def host_array(array, dtype=trt.float32):
    """``array`` in the numpy type of ``dtype``; a value beyond its range fails the build."""
    with np.errstate(over="ignore"):
        values = np.ascontiguousarray(array, dtype=_NUMPY_TYPES[dtype])
    if not np.isfinite(values).all():
        raise ValueError(f"ConvNeXt V2 constant overflows {np.dtype(values.dtype).name}")
    return values


def constant(network, array, dtype=trt.float32):
    values = host_array(array, dtype)
    return output(network.add_constant(values.shape, values), dtype)


def scalar(network, value, dtype=trt.float32):
    return constant(network, np.full((1, 1, 1, 1), value, dtype=np.float32), dtype)


def cast(network, value, dtype):
    if value.dtype == dtype:
        return value
    return output(network.add_cast(value, dtype), dtype)


def elementwise(network, left, right, operation):
    return output(network.add_elementwise(left, right, operation), left.dtype)


def reduce(network, value, operation, axes):
    return output(network.add_reduce(value, operation, axes, True), value.dtype)


def global_response_norm(network, value, gain, bias):
    """GRN; the spatial sum of squares and the channel mean always run in FP32.

    In an fp16 engine the input is cast to FP32 for the statistics and only the
    per-channel ratio is cast back, so the 9,216-sample sum of squares cannot overflow.
    """
    mul = trt.ElementWiseOperation.PROD
    add = trt.ElementWiseOperation.SUM
    dtype = value.dtype
    wide = cast(network, value, trt.float32)
    squares = elementwise(network, wide, wide, mul)
    spatial_sum = reduce(network, squares, trt.ReduceOperation.SUM, SPATIAL_AXES)
    norm = output(network.add_unary(spatial_sum, trt.UnaryOperation.SQRT))
    mean = reduce(network, norm, trt.ReduceOperation.AVG, 1 << 1)
    denominator = elementwise(network, mean, scalar(network, 1e-6), add)
    ratio = cast(
        network, elementwise(network, norm, denominator, trt.ElementWiseOperation.DIV), dtype
    )
    scaled = elementwise(network, value, ratio, mul)
    weighted = elementwise(
        network, constant(network, gain.reshape(1, -1, 1, 1), dtype), scaled, mul
    )
    shifted = elementwise(
        network, weighted, constant(network, bias.reshape(1, -1, 1, 1), dtype), add
    )
    return elementwise(network, shifted, value, add)
