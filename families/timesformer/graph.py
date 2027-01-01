# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed TensorRT graph for divided space-time attention.

The transformer layers run in the work type of the build (float16 or float32).
The patch embedding, the position and time tables, the layer-norm statistics,
the final norm and the classifier stay float32, and so does the engine I/O.
"""

import math

import numpy as np
import tensorrt as trt


class Graph:
    def __init__(self, network, config, weights, work=trt.float32, quant=None):
        self.network = network
        self.quant = quant
        self.work = work
        self.config = config
        self.weights = weights
        self.storage = []
        self.frames = config["num_frames"]
        self.width = config["hidden_size"]
        self.patches = (config["image_size"] // config["patch_size"]) ** 2

    def constant(self, value, dtype=np.float32):
        value = np.ascontiguousarray(value, dtype=dtype)
        self.storage.append(value)
        return self.network.add_constant(value.shape, trt.Weights(value)).get_output(0)

    def cast(self, tensor, dtype):
        if tensor.dtype == dtype:
            return tensor
        return self.network.add_cast(tensor, dtype).get_output(0)

    def _np_type(self, tensor):
        return np.float16 if tensor.dtype == trt.float16 else np.float32

    def reshape(self, tensor, shape):
        layer = self.network.add_shuffle(tensor)
        layer.reshape_dims = shape
        return layer.get_output(0)

    def transpose(self, tensor, order):
        layer = self.network.add_shuffle(tensor)
        layer.first_transpose = order
        return layer.get_output(0)

    def slice(self, tensor, start, shape):
        return self.network.add_slice(tensor, start, shape, (1,) * len(start)).get_output(0)

    def concat(self, tensors, axis):
        layer = self.network.add_concatenation(tensors)
        layer.axis = axis
        return layer.get_output(0)

    def add(self, x, y):
        return self.network.add_elementwise(x, y, trt.ElementWiseOperation.SUM).get_output(0)

    def multiply(self, x, y):
        return self.network.add_elementwise(x, y, trt.ElementWiseOperation.PROD).get_output(0)

    def scale(self, x, factor):
        return self.multiply(
            x, self.constant(np.full((1,) * len(x.shape), factor), self._np_type(x))
        )

    def matmul(self, x, y, *, transpose_rhs=False):
        rhs = trt.MatrixOperation.TRANSPOSE if transpose_rhs else trt.MatrixOperation.NONE
        return self.network.add_matrix_multiply(x, trt.MatrixOperation.NONE, y, rhs).get_output(0)

    def linear(self, x, name):
        """``x @ weight.T + bias``; the weight and bias take the type of ``x``.

        A projection that ``quant`` names is an FP8 Q/DQ matmul.
        """
        weight = self.weights[name + ".weight"]
        bias = self.weights[name + ".bias"]
        rank = len(x.shape)
        dtype = self._np_type(x)
        if self.quant is not None and self.quant.should_quantize(name):
            product = self.quant.matmul(self.network, x, name, weight)
        else:
            kernel = self.constant(weight.reshape((1,) * (rank - 2) + weight.shape), dtype)
            product = self.matmul(x, kernel, transpose_rhs=True)
        offset = self.constant(bias.reshape((1,) * (rank - 1) + bias.shape), dtype)
        return self.add(product, offset)

    def norm(self, x, name):
        """LayerNorm with float32 statistics; the result has the type of ``x``."""
        original = x.dtype
        x = self.cast(x, trt.float32)
        rank = len(x.shape)
        broadcast_shape = (1,) * (rank - 1) + (self.width,)
        layer = self.network.add_normalization(
            x,
            self.constant(self.weights[name + ".weight"].reshape(broadcast_shape)),
            self.constant(self.weights[name + ".bias"].reshape(broadcast_shape)),
            1 << (rank - 1),
        )
        layer.epsilon = self.config["layer_norm_eps"]
        return self.cast(layer.get_output(0), original)

    def gelu(self, x):
        scaled = self.scale(x, math.sqrt(0.5))
        erf = self.network.add_unary(scaled, trt.UnaryOperation.ERF).get_output(0)
        one = self.constant(np.ones((1,) * len(x.shape)), self._np_type(x))
        return self.multiply(self.scale(x, 0.5), self.add(erf, one))

    def attention(self, x, name):
        groups, tokens, width = x.shape
        heads = self.config["num_attention_heads"]
        dim = width // heads
        qkv = self.linear(x, name + ".attention.qkv")
        q, k, v = [
            self.transpose(
                self.reshape(
                    self.slice(qkv, (0, 0, part * width), (groups, tokens, width)),
                    (groups, tokens, heads, dim),
                ),
                (0, 2, 1, 3),
            )
            for part in range(3)
        ]
        scores = self.matmul(self.scale(q, dim**-0.5), k, transpose_rhs=True)
        softmax = self.network.add_softmax(scores)
        softmax.axes = 1 << 3
        context = self.matmul(softmax.get_output(0), v)
        merged = self.reshape(self.transpose(context, (0, 2, 1, 3)), (groups, tokens, width))
        return self.linear(merged, name + ".output.dense")

    def embeddings(self):
        frames, width, patches = self.frames, self.width, self.patches
        size, patch = self.config["image_size"], self.config["patch_size"]
        x = self.network.add_input("pixel_values", trt.float32, (frames, 3, size, size))
        prefix = "timesformer.embeddings."
        projected = self.network.add_convolution_nd(
            x,
            width,
            (patch, patch),
            trt.Weights(self.weights[prefix + "patch_embeddings.projection.weight"]),
            trt.Weights(self.weights[prefix + "patch_embeddings.projection.bias"]),
        )
        projected.stride_nd = (patch, patch)
        positions = self.weights[prefix + "position_embeddings"]
        cls = self.add(
            self.constant(self.weights[prefix + "cls_token"]), self.constant(positions[:, :1])
        )
        tokens = self.transpose(
            self.reshape(projected.get_output(0), (frames, width, patches)), (0, 2, 1)
        )
        tokens = self.add(tokens, self.constant(positions[:, 1:]))
        tokens = self.add(
            self.transpose(tokens, (1, 0, 2)),
            self.constant(self.weights[prefix + "time_embeddings"]),
        )
        return self.cast(cls, self.work), self.cast(tokens, self.work)

    def encoder_layer(self, cls, patches, name):
        width = self.width
        temporal = self.attention(
            self.norm(patches, name + ".temporal_layernorm"), name + ".temporal_attention"
        )
        patches = self.add(patches, self.linear(temporal, name + ".temporal_dense"))
        spatial_input = self.concat(
            [self.concat([cls] * self.frames, 0), self.transpose(patches, (1, 0, 2))], 1
        )
        spatial = self.attention(
            self.norm(spatial_input, name + ".layernorm_before"), name + ".attention"
        )
        cls_frames = self.slice(spatial, (0, 0, 0), (self.frames, 1, width))
        cls_average = self.network.add_reduce(cls_frames, trt.ReduceOperation.AVG, 1, True)
        cls = self.add(cls, cls_average.get_output(0))
        spatial_patches = self.slice(spatial, (0, 1, 0), (self.frames, self.patches, width))
        patches = self.add(patches, self.transpose(spatial_patches, (1, 0, 2)))

        tokens = self.concat(
            [cls, self.reshape(patches, (1, self.patches * self.frames, width))], 1
        )
        mlp = self.linear(
            self.norm(tokens, name + ".layernorm_after"), name + ".intermediate.dense"
        )
        tokens = self.add(tokens, self.linear(self.gelu(mlp), name + ".output.dense"))
        cls = self.slice(tokens, (0, 0, 0), (1, 1, width))
        patches = self.slice(tokens, (0, 1, 0), (1, self.patches * self.frames, width))
        return cls, self.reshape(patches, (self.patches, self.frames, width))

    def build(self):
        cls, patches = self.embeddings()
        for index in range(self.config["num_hidden_layers"]):
            cls, patches = self.encoder_layer(cls, patches, f"timesformer.encoder.layer.{index}")
        # The final normalization is per token, and the classifier reads only CLS.
        cls = self.norm(self.cast(cls, trt.float32), "timesformer.layernorm")
        logits = self.linear(self.reshape(cls, (1, self.width)), "classifier")
        logits.name = "logits"
        self.network.mark_output(logits)


def compile_engine(config, weights, verbose=False, precision="fp32", quant=None):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    work = {"fp32": trt.float32, "fp16": trt.float16}[precision]
    if quant is not None:
        # Kernel names of the FP8 GEMMs are visible in the engine inspector.
        options.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    graph = Graph(network, config, weights, work, quant)
    graph.build()
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError("timesformer TensorRT build failed")
    return bytes(plan)
