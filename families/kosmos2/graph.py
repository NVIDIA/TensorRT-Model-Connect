# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Family-private TensorRT graph primitives."""

import numpy as np
import tensorrt as trt

# Graph precision -> NumPy and TensorRT type of the work tensors.
WORK_TYPES = {"fp16": (np.float16, trt.float16), "fp32": (np.float32, trt.float32)}
_NUMPY_TYPES = {trt.float16: np.float16, trt.float32: np.float32}


class Graph:
    """Network helpers. Weights and activations use the work type of ``precision``; in fp16
    the layer-norm statistics stay FP32 (``norm``)."""

    def __init__(self, network, weights, precision="fp32"):
        self.n = network
        self.w = weights
        self.storage = []
        self.dtype, self.work = WORK_TYPES[precision]

    def weight(self, name):
        if name not in self.w:
            raise ValueError(f"KOSMOS-2 checkpoint is missing {name}")
        value = np.ascontiguousarray(self.w[name], dtype=np.float32)
        if not np.isfinite(value).all():
            raise ValueError(f"KOSMOS-2 checkpoint contains nonfinite {name}")
        self.storage.append(value)
        return value

    def constant(self, value, dtype=None):
        """A constant; floating-point values use the work type unless ``dtype`` is given."""
        value = np.asarray(value)
        if dtype is None and np.issubdtype(value.dtype, np.floating):
            dtype = self.dtype
        value = value.astype(dtype or value.dtype)
        if not value.ndim:
            value = value.reshape(1)
        value = np.ascontiguousarray(value)
        self.storage.append(value)
        return self.n.add_constant(value.shape, value).get_output(0)

    def binary(self, x, y, op):
        if not isinstance(y, trt.ITensor):
            y = self.constant(np.full((1,) * len(x.shape), y), _NUMPY_TYPES[x.dtype])
        return self.n.add_elementwise(x, y, op).get_output(0)

    def add(self, x, y):
        return self.binary(x, y, trt.ElementWiseOperation.SUM)

    def sub(self, x, y):
        return self.binary(x, y, trt.ElementWiseOperation.SUB)

    def mul(self, x, y):
        return self.binary(x, y, trt.ElementWiseOperation.PROD)

    def div(self, x, y):
        return self.binary(x, y, trt.ElementWiseOperation.DIV)

    def cast(self, x, dtype):
        if x.dtype == dtype:
            return x
        return self.n.add_cast(x, dtype).get_output(0)

    def unary(self, x, op):
        return self.n.add_unary(x, op).get_output(0)

    def activate(self, x, kind):
        return self.n.add_activation(x, kind).get_output(0)

    def relu(self, x):
        return self.activate(x, trt.ActivationType.RELU)

    def gelu(self, x):
        return self.activate(x, trt.ActivationType.GELU_ERF)

    def reshape(self, x, shape, transpose=None):
        layer = self.n.add_shuffle(x)
        layer.reshape_dims = tuple(shape)
        if transpose is not None:
            layer.second_transpose = tuple(transpose)
        return layer.get_output(0)

    def transpose(self, x, order):
        layer = self.n.add_shuffle(x)
        layer.first_transpose = tuple(order)
        return layer.get_output(0)

    def cat(self, values, axis):
        layer = self.n.add_concatenation(values)
        layer.axis = axis
        return layer.get_output(0)

    def slice(self, x, start, size):
        return self.n.add_slice(x, tuple(start), tuple(size), (1,) * len(size)).get_output(0)

    def linear(self, x, name, bias=True):
        weight = self.weight(name + ".weight")
        w = self.constant(weight.reshape((1,) * (len(x.shape) - 2) + weight.shape))
        y = self.n.add_matrix_multiply(
            x, trt.MatrixOperation.NONE, w, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        if bias:
            y = self.add(
                y,
                self.constant(
                    self.weight(name + ".bias").reshape((1,) * (len(x.shape) - 1) + (-1,))
                ),
            )
        return y

    def norm(self, x, name, eps):
        """LayerNorm over the last axis with FP32 statistics, in the work type."""
        shape = (1,) * (len(x.shape) - 1) + (-1,)
        layer = self.n.add_normalization(
            self.cast(x, trt.float32),
            self.constant(self.weight(name + ".weight").reshape(shape), np.float32),
            self.constant(self.weight(name + ".bias").reshape(shape), np.float32),
            1 << (len(x.shape) - 1),
        )
        layer.epsilon = eps
        return self.cast(layer.get_output(0), self.work)

    def storage_of(self, value):
        """``value`` in the work type, kept alive until serialization."""
        value = np.ascontiguousarray(value, dtype=self.dtype)
        self.storage.append(value)
        return value

    def conv(self, x, name, stride=1, padding=0, deconv=False):
        w = self.storage_of(self.weight(name + ".weight"))
        bias = trt.Weights()
        if name + ".bias" in self.w:
            bias = self.storage_of(self.weight(name + ".bias"))
        create = self.n.add_deconvolution_nd if deconv else self.n.add_convolution_nd
        layer = create(x, w.shape[1] if deconv else w.shape[0], w.shape[2:], w, bias)
        layer.stride_nd = (stride, stride)
        layer.padding_nd = (padding, padding)
        return layer.get_output(0)
