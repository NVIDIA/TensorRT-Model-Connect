# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FP32 graphs for the dequantized MiniMax-M2.5 checkpoint.

Weights are inputs, so the same engine serves each transformer layer and expert.
The native owner pages source tensors; all activation math belongs to TensorRT.
E4M3 projections arrive as stored bytes with their FP32 128x128 block scales and
TensorRT expands them; BF16 and FP32 checkpoint matrices keep their stored type.
With ``compute="fp8"`` the projections are E4M3 GEMMs instead (see ``block_fp8``).
"""

import numpy as np
import tensorrt as trt


class Graph:
    def __init__(self, network, profile, capacity, compute="fp32"):
        if compute not in ("fp32", "fp8"):
            raise ValueError("minimax_m2 projections compute in fp32 or fp8")
        self.net, self.profile, self.capacity = network, profile, capacity
        self.compute = compute
        self.storage = []

    def constant(self, value, dtype=np.float32):
        value = np.ascontiguousarray(value, dtype=dtype)
        self.storage.append(value)
        return self.net.add_constant(value.shape, value).get_output(0)

    def scalar(self, value):
        value = np.array(value, dtype=np.float32)
        self.storage.append(value)
        return self.net.add_constant((), value).get_output(0)

    def input(self, name, shape, dtype=trt.float32):
        value = self.net.add_input(name, dtype, shape)
        if -1 in shape:
            self.profile.set_shape(
                name,
                tuple(1 if d == -1 else d for d in shape),
                tuple(min(16, self.capacity) if d == -1 else d for d in shape),
                tuple(self.capacity if d == -1 else d for d in shape),
            )
        return value

    def op(self, x, y, operation=trt.ElementWiseOperation.SUM):
        return self.net.add_elementwise(x, y, operation).get_output(0)

    def product(self, x, y):
        return self.op(x, y, trt.ElementWiseOperation.PROD)

    def reshape(self, x, shape, transpose=None):
        layer = self.net.add_shuffle(x)
        if transpose is not None:
            layer.first_transpose = trt.Permutation(transpose)
        layer.reshape_dims = shape
        return layer.get_output(0)

    def mm(self, x, y, transpose=True):
        return self.net.add_matrix_multiply(
            x,
            trt.MatrixOperation.NONE,
            y,
            trt.MatrixOperation.TRANSPOSE if transpose else trt.MatrixOperation.NONE,
        ).get_output(0)

    def norm(self, x, weight):
        axis = 1 << (len(x.shape) - 1)
        squared = self.product(x, x)
        variance = self.net.add_reduce(squared, trt.ReduceOperation.AVG, axis, True).get_output(0)
        epsilon = self.constant(np.full((1,) * len(x.shape), 1e-6))
        root = self.net.add_unary(self.op(variance, epsilon), trt.UnaryOperation.SQRT).get_output(0)
        return self.product(self.op(x, root, trt.ElementWiseOperation.DIV), weight)

    def length(self, x):
        shape = self.net.add_shape(x).get_output(0)
        return self.net.add_slice(shape, (0,), (1,), (1,)).get_output(0)

    def shape(self, *parts):
        parts = [self.constant([p], np.int64) if isinstance(p, int) else p for p in parts]
        return self.net.add_concatenation(parts).get_output(0)

    def table(self, values, length):
        value = self.constant(values)
        layer = self.net.add_slice(value, (0, 0, 0), value.shape, (1, 1, 1))
        layer.set_input(2, self.shape(length, *value.shape[1:]))
        return layer.get_output(0)

    def rope(self, x, heads):
        # M2.5 rotates only the first 64 features, after per-layer Q/K RMSNorm.
        x = self.reshape(x, (-1, heads, 128))
        length = self.length(x)
        a = self.net.add_slice(x, (0, 0, 0), (1, heads, 32), (1, 1, 1))
        b = self.net.add_slice(x, (0, 0, 32), (1, heads, 32), (1, 1, 1))
        tail = self.net.add_slice(x, (0, 0, 64), (1, heads, 64), (1, 1, 1))
        for layer, width in [(a, 32), (b, 32), (tail, 64)]:
            layer.set_input(2, self.shape(length, heads, width))
        # Upstream computes frequencies in FP32, including the exponentiation.
        inverse = 1.0 / np.power(np.float32(5e6), np.arange(0, 64, 2, dtype=np.float32) / 64)
        angles = np.arange(self.capacity, dtype=np.float32)[:, None, None] * inverse[None, None, :]
        cos, sin = self.table(np.cos(angles), length), self.table(np.sin(angles), length)
        first = self.op(
            self.product(a.get_output(0), cos),
            self.product(b.get_output(0), sin),
            trt.ElementWiseOperation.SUB,
        )
        second = self.op(self.product(b.get_output(0), cos), self.product(a.get_output(0), sin))
        joined = self.net.add_concatenation([first, second, tail.get_output(0)])
        joined.axis = 2
        return joined.get_output(0)

    def cast(self, x, dtype):
        return x if x.dtype == dtype else self.net.add_cast(x, dtype).get_output(0)

    def projection(self, x, name, n, k):
        # Source E4M3 bytes and FP32 block scales; the expansion is exact in FP32.
        weight = self.input(name, (n, k), trt.fp8)
        scale = self.input(name + "_scale", ((n + 127) // 128, (k + 127) // 128))
        if self.compute == "fp8":
            return self.block_fp8(x, weight, scale, n, k)
        expanded = self.net.add_dequantize(weight, scale, trt.float32)
        expanded.block_shape = trt.Dims([128, 128])
        return self.mm(x, expanded.get_output(0))

    def unit_fp8(self, x):
        one = self.scalar(1.0)
        quantized = self.net.add_quantize(x, one, trt.fp8).get_output(0)
        return self.net.add_dequantize(quantized, one, trt.float32).get_output(0)

    def block_fp8(self, x, weight, scale, n, k):
        # The checkpoint's own scheme: dynamic E4M3 activations per token and 128-wide K group
        # against the stored 128x128 weight blocks. TensorRT 11.5 has no GEMM with both block
        # scales, so each K group is one batched E4M3 GEMM and the scales apply to its FP32 sum.
        groups = k // 128
        x = self.reshape(self.reshape(x, (-1, groups, 128)), (groups, -1, 128), (1, 0, 2))
        absolute = self.net.add_unary(x, trt.UnaryOperation.ABS).get_output(0)
        amax = self.net.add_reduce(absolute, trt.ReduceOperation.MAX, 1 << 2, True).get_output(0)
        x_scale = self.op(
            self.product(amax, self.constant([[[1.0 / 448.0]]])),
            self.constant([[[1e-12]]]),
            trt.ElementWiseOperation.MAX,
        )
        x = self.unit_fp8(self.op(x, x_scale, trt.ElementWiseOperation.DIV))
        w = self.net.add_dequantize(weight, self.scalar(1.0), trt.float32).get_output(0)
        w = self.reshape(self.reshape(w, (n, groups, 128)), (groups, n, 128), (1, 0, 2))
        # Weight scales [n/128, groups] -> [groups, 1, n].
        w_scale = self.reshape(scale, (groups, n // 128, 1), (1, 0))
        w_scale = self.net.add_concatenation([w_scale] * 128)
        w_scale.axis = 2
        w_scale = self.reshape(w_scale.get_output(0), (groups, 1, n))
        partial = self.product(self.product(self.mm(x, w), x_scale), w_scale)
        return self.net.add_reduce(partial, trt.ReduceOperation.SUM, 1, False).get_output(0)

    def dense(self, x, name, n, k, dtype):
        return self.mm(x, self.cast(self.input(name, (n, k), dtype), trt.float32))

    def embedding(self):
        ids = self.input("ids", (-1,), trt.int32)
        weight = self.input("weight", (200064, 3072), trt.bfloat16)
        return {"result": self.cast(self.net.add_gather(weight, ids, 0).get_output(0), trt.float32)}

    def attention(self):
        hidden = self.input("hidden", (-1, 3072))
        normalized = self.norm(hidden, self.input("norm", (1, 3072)))
        query = self.norm(
            self.projection(normalized, "query", 6144, 3072), self.input("qnorm", (1, 6144))
        )
        key = self.norm(
            self.projection(normalized, "key", 1024, 3072), self.input("knorm", (1, 1024))
        )
        value = self.projection(normalized, "value", 1024, 3072)
        query = self.reshape(self.rope(query, 48), (8, 6, -1, 128), (1, 0, 2))
        key = self.reshape(self.rope(key, 8), (8, 1, -1, 128), (1, 0, 2))
        value = self.reshape(self.reshape(value, (-1, 8, 128)), (8, 1, -1, 128), (1, 0, 2))
        scores = self.product(self.mm(query, key), self.constant([[[[128**-0.5]]]]))
        length = self.length(hidden)
        mask = self.constant(
            np.triu(
                np.full((self.capacity, self.capacity), np.finfo(np.float32).min, np.float32), 1
            )
        )
        crop = self.net.add_slice(mask, (0, 0), (1, 1), (1, 1))
        crop.set_input(2, self.shape(length, length))
        mask_shape = self.net.add_shuffle(crop.get_output(0))
        mask_shape.set_input(1, self.shape(1, 1, length, length))
        scores = self.op(scores, mask_shape.get_output(0))
        softmax = self.net.add_softmax(scores)
        softmax.axes = 1 << 3
        context = self.mm(softmax.get_output(0), value, transpose=False)
        context = self.reshape(context, (48, -1, 128))
        context = self.reshape(context, (-1, 6144), (1, 0, 2))
        projected = self.projection(context, "output", 3072, 6144)
        return {"result": self.op(hidden, projected)}

    def route(self):
        hidden = self.input("hidden", (-1, 3072))
        normalized = self.norm(hidden, self.input("norm", (1, 3072)))
        logits = self.dense(normalized, "router", 256, 3072, trt.float32)
        scores = self.net.add_activation(logits, trt.ActivationType.SIGMOID).get_output(0)
        biased = self.op(scores, self.input("bias", (1, 256)))
        ids = self.net.add_topk(biased, trt.TopKOperation.MAX, 8, 1 << 1).get_output(1)
        gather = self.net.add_gather_v2(scores, ids, trt.GatherMode.ELEMENT)
        gather.axis = 1
        weights = gather.get_output(0)
        total = self.net.add_reduce(weights, trt.ReduceOperation.SUM, 1 << 1, True).get_output(0)
        return {
            "normalized": normalized,
            "ids": ids,
            "weights": self.op(weights, total, trt.ElementWiseOperation.DIV),
        }

    def expert(self):
        hidden = self.input("hidden", (-1, 3072))
        gate = self.projection(hidden, "gate", 1536, 3072)
        up = self.projection(hidden, "up", 1536, 3072)
        sigmoid = self.net.add_activation(gate, trt.ActivationType.SIGMOID).get_output(0)
        activated = self.product(self.product(gate, sigmoid), up)
        return {"result": self.projection(activated, "down", 3072, 1536)}

    def merge(self):
        residual = self.input("residual", (-1, 3072))
        values = self.input("values", (-1, 8, 3072))
        weights = self.reshape(self.input("weights", (-1, 8)), (-1, 8, 1))
        weighted = self.product(values, weights)
        total = self.net.add_reduce(weighted, trt.ReduceOperation.SUM, 1 << 1, False).get_output(0)
        return {"result": self.op(residual, total)}

    def head(self):
        hidden = self.input("hidden", (-1, 3072))
        last = self.net.add_slice(hidden, (0, 0), (1, 3072), (1, 1))
        last.set_input(
            1, self.shape(self.op(self.length(hidden), self.constant([-1], np.int64)), 0)
        )
        normalized = self.norm(last.get_output(0), self.input("norm", (1, 3072)))
        return {"logits": self.dense(normalized, "weight", 200064, 3072, trt.bfloat16)}
