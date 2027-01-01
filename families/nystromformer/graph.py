# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed fp16 or FP32 graph for the checkpoint's full-attention path.

In fp16 the weights, embeddings, residual stream, attention, convolution and GEMMs are
float16; every layer norm takes its statistics in float32, and the logits leave the
engine as float32 in both precisions.
"""

import numpy as np
import tensorrt as trt

from .config import PRECISIONS


class Graph:
    def __init__(self, network, weights, config, precision="fp16", projections=None):
        if precision not in PRECISIONS:
            raise ValueError(f"nystromformer builds {PRECISIONS}, got {precision!r}")
        self.network = network
        self.weights = weights
        self.config = config
        self.used = set()
        self.dtype = np.float16 if precision == "fp16" else np.float32
        self.trt_type = trt.float16 if precision == "fp16" else trt.float32
        # TensorRT reads constant data when the engine is built; keep every array alive.
        self.arrays = []
        # Optional hook (FP8 calibration or quantization) for the projections.
        self.projections = projections

    def keep(self, data, dtype=None):
        array = np.ascontiguousarray(data, dtype=dtype or self.dtype)
        self.arrays.append(array)
        return array

    def constant(self, data, dtype=None):
        array = self.keep(data, dtype)
        return self.network.add_constant(array.shape, array).get_output(0)

    def cast(self, x, dtype):
        return x if x.dtype == dtype else self.network.add_cast(x, dtype).get_output(0)

    def weight(self, name, shape=None):
        array = self.weights[name]
        if shape is not None and array.shape != shape:
            raise ValueError(f"nystromformer {name} has shape {array.shape}, expected {shape}")
        self.used.add(name)
        return array

    def add(self, x, y):
        return self.network.add_elementwise(x, y, trt.ElementWiseOperation.SUM).get_output(0)

    def multiply(self, x, y):
        return self.network.add_elementwise(x, y, trt.ElementWiseOperation.PROD).get_output(0)

    def linear(self, x, name, width):
        if self.projections is not None:
            output = self.projections.linear(self, x, name, width)
            if output is not None:
                return output
        kernel = self.constant(self.weight(name + ".weight", (width, x.shape[-1])))
        bias = self.constant(self.weight(name + ".bias", (width,))[None, :])
        return self.add(self.matmul(x, kernel, transpose=True), bias)

    def matmul(self, x, y, *, transpose=False):
        right = trt.MatrixOperation.TRANSPOSE if transpose else trt.MatrixOperation.NONE
        return self.network.add_matrix_multiply(x, trt.MatrixOperation.NONE, y, right).get_output(0)

    def reshape(self, x, dimensions):
        layer = self.network.add_shuffle(x)
        layer.reshape_dims = dimensions
        return layer.get_output(0)

    def transpose(self, x, permutation):
        layer = self.network.add_shuffle(x)
        layer.first_transpose = permutation
        return layer.get_output(0)

    def norm(self, x, name):
        # Statistics in float32 for both precisions; the result returns to the network type.
        width = self.config.width
        gamma = self.constant(self.weight(name + ".weight", (width,))[None, :], np.float32)
        beta = self.constant(self.weight(name + ".bias", (width,))[None, :], np.float32)
        layer = self.network.add_normalization_v2(self.cast(x, trt.float32), gamma, beta, 1 << 1)
        layer.epsilon = self.config.epsilon
        return self.cast(layer.get_output(0), self.trt_type)

    def gelu(self, x):
        return self.network.add_activation(x, trt.ActivationType.GELU_TANH).get_output(0)

    def embeddings(self, ids, positions):
        name = "nystromformer.embeddings"
        width = self.config.width
        table = self.constant(
            self.weight(name + ".word_embeddings.weight", (self.config.vocabulary, width))
        )
        tokens = self.network.add_gather(table, ids, 0).get_output(0)
        position_table = self.constant(
            self.weight(
                name + ".position_embeddings.weight", (self.config.position_table_rows, width)
            )
        )
        positional = self.network.add_gather(position_table, positions, 0).get_output(0)
        type_table = self.weight(name + ".token_type_embeddings.weight")
        if type_table.ndim != 2 or type_table.shape[0] < 1 or type_table.shape[1] != width:
            raise ValueError("nystromformer has an invalid token type embedding table")
        token_type = self.constant(type_table[:1])
        return self.norm(
            self.add(self.add(tokens, token_type), positional), name + ".LayerNorm"
        ), table

    def attention(self, x, name):
        c = self.config
        scale = self.constant(np.full((1, 1, 1), c.head_size**-0.25))

        def projection(kind):
            tensor = self.linear(x, name + "." + kind, c.width)
            tensor = self.reshape(tensor, (-1, c.heads, c.head_size))
            return self.transpose(tensor, (1, 0, 2))

        query = self.multiply(projection("query"), scale)
        key = self.multiply(projection("key"), scale)
        value = projection("value")
        scores = self.matmul(query, key, transpose=True)
        softmax = self.network.add_softmax(scores)
        softmax.axes = 1 << 2
        attention = self.matmul(softmax.get_output(0), value)
        kernel = self.keep(self.weight(name + ".conv.weight", (c.heads, 1, c.convolution, 1)))
        conv = self.network.add_convolution_nd(
            self.reshape(value, (1, c.heads, -1, c.head_size)),
            c.heads,
            (c.convolution, 1),
            kernel,
        )
        conv.num_groups = c.heads
        conv.padding_nd = (c.convolution // 2, 0)
        local = self.reshape(conv.get_output(0), (c.heads, -1, c.head_size))
        context = self.transpose(self.add(attention, local), (1, 0, 2))
        return self.reshape(context, (-1, c.width))

    def scores(self, ids, positions):
        x, embedding_table = self.embeddings(ids, positions)
        c = self.config
        for index in range(c.layers):
            name = f"nystromformer.encoder.layer.{index}"
            attended = self.attention(x, name + ".attention.self")
            attended = self.linear(attended, name + ".attention.output.dense", c.width)
            x = self.norm(self.add(x, attended), name + ".attention.output.LayerNorm")
            feedforward = self.gelu(self.linear(x, name + ".intermediate.dense", c.intermediate))
            feedforward = self.linear(feedforward, name + ".output.dense", c.width)
            x = self.norm(self.add(x, feedforward), name + ".output.LayerNorm")
        name = "cls.predictions"
        x = self.gelu(self.linear(x, name + ".transform.dense", c.width))
        x = self.norm(x, name + ".transform.LayerNorm")
        bias = self.constant(self.weight(name + ".bias", (c.vocabulary,))[None, :])
        return self.cast(
            self.add(self.matmul(x, embedding_table, transpose=True), bias), trt.float32
        )
