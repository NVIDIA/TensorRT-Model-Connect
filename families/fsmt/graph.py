# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed FSMT encoder and decoder prefix networks.

The projections, the attention matrix products, the shared embedding table and the output
projection run in the build precision (fp16 by default, or FP32). The embedding sums, the
residual stream, the layer norms, ReLU, the masked softmax, the logits and the engine inputs and
outputs stay FP32 in every precision.
"""

import math

import numpy as np
import tensorrt as trt

from .weights import EMBEDDING


EW = trt.ElementWiseOperation
MM = trt.MatrixOperation
PRECISIONS = {"fp32": (trt.float32, np.float32), "fp16": (trt.float16, np.float16)}


class Graph:
    def __init__(self, network, weights, width, precision="fp32", quant_ctx=None):
        self.network = network
        self.weights = weights
        self.width = width
        self.dtype, self.np_dtype = PRECISIONS[precision]
        self.quant_ctx = quant_ctx
        self.constants = []

    def constant(self, value, dtype=np.float32):
        array = np.ascontiguousarray(value, dtype=dtype)
        self.constants.append(array)
        return self.network.add_constant(array.shape, array).get_output(0)

    def cast(self, value, dtype):
        if value.dtype == dtype:
            return value
        return self.network.add_cast(value, dtype).get_output(0)

    def binary(self, left, right, op):
        return self.network.add_elementwise(left, right, op).get_output(0)

    def reshape(self, value, shape, *, before=None, after=None):
        layer = self.network.add_shuffle(value)
        if before is not None:
            layer.first_transpose = before
        layer.reshape_dims = shape
        if after is not None:
            layer.second_transpose = after
        return layer.get_output(0)

    def matmul(self, lhs, rhs, *, transpose=False):
        op = MM.TRANSPOSE if transpose else MM.NONE
        return self.network.add_matrix_multiply(lhs, MM.NONE, rhs, op).get_output(0)

    def gather(self, value, indices):
        return self.network.add_gather(value, indices, 0).get_output(0)

    def linear(self, value, prefix):
        """``value @ weight.T + bias`` in the build precision (FP8 GEMM when quantized)."""
        value = self.cast(value, self.dtype)
        if self.quant_ctx is not None and self.quant_ctx.should_quantize(prefix):
            result = self.quant_ctx.linear(trt, self.network, value, prefix)
        else:
            weight = self.constant(self.weights[f"{prefix}.weight"], self.np_dtype)
            result = self.matmul(value, weight, transpose=True)
        bias = self.constant(self.weights[f"{prefix}.bias"][None, :], self.np_dtype)
        return self.binary(result, bias, EW.SUM)

    def norm(self, value, prefix):
        weight = self.constant(self.weights[f"{prefix}.weight"][None, :])
        bias = self.constant(self.weights[f"{prefix}.bias"][None, :])
        layer = self.network.add_normalization(value, weight, bias, 1 << 1)
        layer.epsilon = 1e-5
        return layer.get_output(0)

    def embed(self, ids, positions, tower):
        table = self.constant(self.weights[EMBEDDING], self.np_dtype)
        tokens = self.cast(self.gather(table, ids), trt.float32)
        scaled = self.binary(tokens, self.constant([[math.sqrt(self.width)]]), EW.PROD)
        pos = self.gather(
            self.constant(self.weights[f"model.{tower}.embed_positions.weight"]), positions
        )
        return self.binary(scaled, pos, EW.SUM)

    def attention(self, hidden, memory, visible, heads, prefix):
        depth = self.width // heads
        query = self.linear(hidden, f"{prefix}.q_proj")
        query = self.binary(
            query, self.constant([[1.0 / math.sqrt(depth)]], self.np_dtype), EW.PROD
        )
        key = self.linear(memory, f"{prefix}.k_proj")
        value = self.linear(memory, f"{prefix}.v_proj")
        query, key, value = (
            self.reshape(tensor, (-1, heads, depth), after=(1, 0, 2))
            for tensor in (query, key, value)
        )
        scores = self.cast(self.matmul(query, key, transpose=True), trt.float32)
        masked = self.network.add_select(
            visible, scores, self.constant([[[-np.finfo(np.float32).max]]])
        ).get_output(0)
        softmax = self.network.add_softmax(masked)
        softmax.axes = 1 << 2
        mixture = self.matmul(self.cast(softmax.get_output(0), self.dtype), value)
        rows = self.reshape(mixture, (-1, self.width), before=(1, 0, 2))
        output = self.cast(self.linear(rows, f"{prefix}.out_proj"), trt.float32)
        return self.norm(self.binary(hidden, output, EW.SUM), f"{prefix}_layer_norm")

    def ffn(self, hidden, prefix):
        value = self.cast(self.linear(hidden, f"{prefix}.fc1"), trt.float32)
        activated = self.network.add_activation(value, trt.ActivationType.RELU).get_output(0)
        value = self.cast(self.linear(activated, f"{prefix}.fc2"), trt.float32)
        return self.norm(self.binary(hidden, value, EW.SUM), f"{prefix}.final_layer_norm")

    def visible(self, mask, shape):
        flags = self.network.add_cast(mask, trt.bool).get_output(0)
        return self.reshape(flags, shape)


def _build(config, weights, tower, verbose, precision="fp32", quant_ctx=None):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 1
    options.clear_flag(trt.BuilderFlag.TF32)
    options.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    profile = builder.create_optimization_profile()
    if quant_ctx is not None:
        quant_ctx.configure_build(trt, options)
    g = Graph(network, weights, config.width, precision, quant_ctx)

    def input_tensor(name, dtype, shape):
        tensor = network.add_input(name, dtype, shape)
        if tensor is None:
            raise RuntimeError(f"TensorRT refused FSMT input {name}")
        if -1 in shape:
            extents = tuple(
                tuple(size if axis == -1 else axis for axis in shape)
                for size in (1, min(32, config.capacity), config.capacity)
            )
            profile.set_shape(name, *extents)
            if tuple(tuple(dims) for dims in profile.get_shape(name)) != extents:
                raise RuntimeError(f"TensorRT refused FSMT profile for {name}")
        return tensor

    ids = input_tensor("ids", trt.int32, (-1,))
    positions = input_tensor("positions", trt.int32, (-1,))
    source_mask = input_tensor("source_mask", trt.int32, (-1,))
    visible = g.visible(source_mask, (1, 1, -1))
    hidden = g.embed(ids, positions, tower)
    if tower == "encoder":
        for index in range(config.encoder_layers):
            prefix = f"model.encoder.layers.{index}"
            hidden = g.attention(hidden, hidden, visible, config.encoder_heads, f"{prefix}.self_attn")
            hidden = g.ffn(hidden, prefix)
        hidden.name = "encoder_hidden"
        network.mark_output(hidden)
    else:
        memory = input_tensor("encoder_hidden", trt.float32, (-1, config.width))
        causal = input_tensor("causal", trt.int32, (1, -1, -1))
        causal = network.add_cast(causal, trt.bool).get_output(0)
        row = input_tensor("last_row", trt.int32, (1,))
        for index in range(config.decoder_layers):
            prefix = f"model.decoder.layers.{index}"
            hidden = g.attention(hidden, hidden, causal, config.decoder_heads, f"{prefix}.self_attn")
            hidden = g.attention(hidden, memory, visible, config.decoder_heads, f"{prefix}.encoder_attn")
            hidden = g.ffn(hidden, prefix)
        last = g.cast(g.gather(hidden, row), g.dtype)
        table = g.constant(weights[EMBEDDING], g.np_dtype)
        logits = g.cast(g.matmul(last, table, transpose=True), trt.float32)
        logits.name = "logits"
        network.mark_output(logits)
    if options.add_optimization_profile(profile) != 0:
        raise RuntimeError("TensorRT refused FSMT optimization profile")
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError(f"TensorRT failed to build the FSMT {tower}")
    return bytes(plan)


def build_encoder(config, weights, verbose, precision="fp32", quant_ctx=None):
    return _build(config, weights, "encoder", verbose, precision, quant_ctx)


def build_decoder(config, weights, verbose, precision="fp32", quant_ctx=None):
    return _build(config, weights, "decoder", verbose, precision, quant_ctx)
