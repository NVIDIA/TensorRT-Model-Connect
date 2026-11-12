# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded short-context M3 graphs; TensorRT graphs with family-owned BYOK precision reductions."""

import numpy as np
import tensorrt as trt
from .precision import add_normalization, add_merge, add_precision_kernel, add_nv_input
from .projection import ProjectionMath


class Graph(ProjectionMath):
    def __init__(self, network, profile, capacity):
        self.net = network
        self.profile = profile
        self.capacity = capacity
        self.storage = []

    def round(self, x):
        """Preserve BF16 activation boundaries with explicit FP32 arithmetic islands."""
        value = self.net.add_cast(x, trt.bfloat16).get_output(0)
        return self.net.add_cast(value, trt.float32).get_output(0)

    def constant(self, value, dtype=np.float32):
        value = np.ascontiguousarray(value, dtype=dtype)
        self.storage.append(value)
        return self.net.add_constant(value.shape, value).get_output(0)

    def input(self, name, shape, dtype=trt.float32):
        tensor = self.net.add_input(name, dtype, shape)
        if -1 in shape:
            minimum = tuple(1 if x == -1 else x for x in shape)
            optimum = tuple(min(16, self.capacity) if x == -1 else x for x in shape)
            maximum = tuple(self.capacity if x == -1 else x for x in shape)
            self.profile.set_shape(name, minimum, optimum, maximum)
        return tensor

    def shape(self, *values):
        values = [self.constant([x], np.int64) if isinstance(x, int) else x for x in values]
        return self.net.add_concatenation(values).get_output(0)

    def length(self, x):
        shape = self.net.add_shape(x).get_output(0)
        return self.net.add_slice(shape, (0,), (1,), (1,)).get_output(0)

    def reshape(self, x, shape, transpose=None):
        layer = self.net.add_shuffle(x)
        if transpose is not None:
            layer.first_transpose = trt.Permutation(transpose)
        layer.reshape_dims = shape
        return layer.get_output(0)

    def op(self, x, y, kind=trt.ElementWiseOperation.SUM):
        return self.net.add_elementwise(x, y, kind).get_output(0)

    def product(self, x, y):
        return self.op(x, y, trt.ElementWiseOperation.PROD)

    def scale(self, x, value):
        return self.product(x, self.constant(np.full((1,) * len(x.shape), value)))

    def norm(self, x, weight, width):
        return add_normalization(self.net, x, weight)

    def quantize(self, x, kind):
        if kind == "mx":
            quant = self.net.add_dynamic_quantize(x, 1, 32, trt.fp8, trt.DataType.E8M0)
            scale = quant.get_output(1)
        else:
            one = self.constant([1.0])
            # Compare in the original domain: reciprocal-scale multiplication
            # can move an exact FP4 midpoint across its round-to-even boundary.
            # FP8 scales times these dyadic midpoints are exact in FP32.
            width = x.shape[1]
            grouped = self.reshape(x, (-1, width // 16, 16))
            absolute = self.net.add_unary(grouped, trt.UnaryOperation.ABS).get_output(0)
            maximum = self.net.add_reduce(
                absolute, trt.ReduceOperation.MAX, 1 << 2, True
            ).get_output(0)
            unscaled = self.op(maximum, self.constant([[[6.0]]]), trt.ElementWiseOperation.DIV)
            encoded_scale = self.net.add_quantize(unscaled, one, trt.fp8).get_output(0)
            scale = self.net.add_dequantize(encoded_scale, one, trt.float32).get_output(0)
            levels = [0, 0.5, 1, 1.5, 2, 3, 4, 6]
            rounded = self.constant([[[0.0]]])
            for index, midpoint in enumerate([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]):
                boundary = self.scale(scale, midpoint)
                above = self.op(absolute, boundary, trt.ElementWiseOperation.GREATER)
                if index % 2:
                    equal = self.op(absolute, boundary, trt.ElementWiseOperation.EQUAL)
                    above = self.op(above, equal, trt.ElementWiseOperation.OR)
                rounded = self.net.add_select(
                    above, self.constant([[[levels[index + 1]]]]), rounded
                ).get_output(0)
            decoded = self.product(rounded, scale)
            negative = self.op(grouped, self.constant([[[0.0]]]), trt.ElementWiseOperation.LESS)
            signed = self.net.add_select(negative, self.scale(decoded, -1), decoded).get_output(0)
            return self.reshape(signed, (-1, width))
        dq = self.net.add_dequantize(quant.get_output(0), scale, trt.float32)
        dq.axis = 1
        return dq.get_output(0)

    def mm(self, x, y, transpose=True):
        return self.net.add_matrix_multiply(
            x,
            trt.MatrixOperation.NONE,
            y,
            trt.MatrixOperation.TRANSPOSE if transpose else trt.MatrixOperation.NONE,
        ).get_output(0)

    def projection(self, x, name, n, k, kind="mx", output_scale=None):
        return self.exact_projection(x, name, n, k, kind, output_scale)

    def feed_forward(self, x, intermediate, kind):
        outer = None
        if kind == "nv":
            quant, broadcast_outer = add_nv_input(self.net, x)
            outer = self.net.add_reduce(
                broadcast_outer, trt.ReduceOperation.MAX, 1 << 1, True
            ).get_output(0)
        else:
            quant = self.quantize(x, kind)
        gate = self.projection(quant, "gate", intermediate, 6144, kind, outer)
        up = self.projection(quant, "up", intermediate, 6144, kind, outer)
        gate = self.op(gate, self.constant([[7.0]]), trt.ElementWiseOperation.MIN)
        clip = self.net.add_activation(up, trt.ActivationType.CLIP)
        clip.alpha, clip.beta = -7.0, 7.0
        up = self.op(clip.get_output(0), self.constant([[1.0]]))
        sigmoid = self.net.add_activation(
            self.scale(gate, 1.702), trt.ActivationType.SIGMOID
        ).get_output(0)
        hidden = self.round(self.product(self.product(gate, sigmoid), up))
        return self.projection(self.quantize(hidden, kind), "down", 6144, intermediate, kind)

    def rope(self, x, heads):
        x = self.reshape(x, (-1, heads, 128))
        positions = np.arange(self.capacity, dtype=np.float64)[:, None]
        inverse = 1.0 / np.power(1e7, np.arange(0, 64, 2, dtype=np.float64) / 64)
        angles = positions * inverse
        return add_precision_kernel(
            self.net, "rope", [x, self.constant(np.cos(angles)), self.constant(np.sin(angles))]
        )

    def attention(self):
        residual = self.input("hidden", (-1, 6144))
        norm = self.norm(residual, self.input("norm", (6144,)), 6144)
        quant = self.quantize(norm, "mx")
        query = self.projection(quant, "query", 8192, 6144)
        key = self.projection(quant, "key", 512, 6144)
        value = self.projection(quant, "value", 512, 6144)
        query = self.norm(self.reshape(query, (-1, 64, 128)), self.input("qnorm", (128,)), 128)
        key = self.norm(self.reshape(key, (-1, 4, 128)), self.input("knorm", (128,)), 128)
        query = self.rope(self.reshape(query, (-1, 8192)), 64)
        key = self.rope(self.reshape(key, (-1, 512)), 4)
        output = add_precision_kernel(
            self.net, "causal_attention", [query, key, self.reshape(value, (-1, 4, 128))]
        )
        output = self.reshape(output, (-1, 8192))
        projected = self.projection(self.quantize(self.round(output), "mx"), "output", 6144, 8192)
        return {"result": self.round(self.op(residual, projected))}

    def dense(self):
        hidden = self.input("hidden", (-1, 6144))
        normalized = self.norm(hidden, self.input("norm", (6144,)), 6144)
        return {"result": self.round(self.op(hidden, self.feed_forward(normalized, 12288, "mx")))}

    def route(self):
        hidden = self.input("hidden", (-1, 6144))
        normalized = self.norm(hidden, self.input("norm", (6144,)), 6144)
        router = self.input("router", (128, 6144))
        logits = self.mm(normalized, router)
        scores = add_precision_kernel(self.net, "router_scores", [logits, normalized, router])
        biased = self.op(scores, self.reshape(self.input("bias", (128,)), (1, 128)))
        topk = self.net.add_topk(biased, trt.TopKOperation.MAX, 4, 1 << 1)
        ids = topk.get_output(1)
        gather = self.net.add_gather_v2(scores, ids, trt.GatherMode.ELEMENT)
        gather.axis = 1
        selected = gather.get_output(0)
        weights = add_precision_kernel(self.net, "router_weights", [selected])
        base = self.feed_forward(normalized, 3072, "mx")
        return {"normalized": normalized, "ids": ids, "weights": weights, "base": base}

    def expert(self):
        return {"result": self.feed_forward(self.input("hidden", (-1, 6144)), 3072, "nv")}

    def merge(self):
        base = self.input("base", (-1, 6144))
        residual = self.input("residual", (-1, 6144))
        values = self.input("values", (-1, 4, 6144))
        weights = self.input("weights", (-1, 4))
        return {"result": add_merge(self.net, residual, base, values, weights)}

    def head(self):
        hidden = self.input("hidden", (-1, 6144))
        last = self.net.add_slice(hidden, (0, 0), (1, 6144), (1, 1))
        start = self.op(self.length(hidden), self.constant([-1], np.int64))
        last.set_input(1, self.shape(start, 0))
        normalized = self.norm(last.get_output(0), self.input("norm", (6144,)), 6144)
        return {"logits": self.mm(normalized, self.input("weight", (200064, 6144)))}

    def embedding(self):
        weight = self.input("weight", (200064, 6144))
        ids = self.input("ids", (-1,), trt.int32)
        return {"result": self.net.add_gather(weight, ids, 0).get_output(0)}
