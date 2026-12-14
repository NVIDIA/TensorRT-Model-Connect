# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP32 graph operators for ConvNeXt V2."""

import numpy as np
import tensorrt as trt

SPATIAL_AXES = (1 << 2) | (1 << 3)


def output(layer):
    if layer is None:
        raise RuntimeError("TensorRT rejected a ConvNeXt V2 layer")
    tensor = layer.get_output(0)
    if tensor.dtype != trt.float32:
        raise RuntimeError("ConvNeXt V2 intermediate tensors must be float32")
    return tensor


def constant(network, array):
    values = np.ascontiguousarray(array, dtype=np.float32)
    return output(network.add_constant(values.shape, values))


def scalar(network, value):
    return constant(network, np.full((1, 1, 1, 1), value, dtype=np.float32))


def elementwise(network, left, right, operation):
    return output(network.add_elementwise(left, right, operation))


def reduce(network, value, operation, axes):
    return output(network.add_reduce(value, operation, axes, True))


def global_response_norm(network, value, gain, bias):
    mul = trt.ElementWiseOperation.PROD
    add = trt.ElementWiseOperation.SUM
    squares = elementwise(network, value, value, mul)
    spatial_sum = reduce(network, squares, trt.ReduceOperation.SUM, SPATIAL_AXES)
    norm = output(network.add_unary(spatial_sum, trt.UnaryOperation.SQRT))
    mean = reduce(network, norm, trt.ReduceOperation.AVG, 1 << 1)
    denominator = elementwise(network, mean, scalar(network, 1e-6), add)
    ratio = elementwise(network, norm, denominator, trt.ElementWiseOperation.DIV)
    scaled = elementwise(network, value, ratio, mul)
    weighted = elementwise(network, constant(network, gain.reshape(1, -1, 1, 1)), scaled, mul)
    shifted = elementwise(network, weighted, constant(network, bias.reshape(1, -1, 1, 1)), add)
    return elementwise(network, shifted, value, add)
