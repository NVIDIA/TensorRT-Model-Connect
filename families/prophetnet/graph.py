# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""fp16 or FP32 encoder and two-stream inference decoder for ProphetNet."""

import math

import numpy as np
import tensorrt as trt

from .config import Config, relative_bucket
from .weights import EMBED

EW = trt.ElementWiseOperation
MM = trt.MatrixOperation
# Work type per precision: weights, activations, softmax and GELU use it.
PRECISIONS = {"fp32": (np.float32, trt.float32), "fp16": (np.float16, trt.float16)}


class Graph:
    def __init__(self, network, weights, config, precision="fp32"):
        self.net = network
        self.weights = weights
        self.cfg = config
        self.constants = {}
        self.buffers = []
        self.dtype, self.trt_dtype = PRECISIONS[precision]

    def constant(self, value, dtype=None):
        array = np.ascontiguousarray(value, dtype=self.dtype if dtype is None else dtype)
        self.buffers.append(array)
        return self.net.add_constant(array.shape, array).get_output(0)

    def weight(self, name, *, row=False):
        if name not in self.constants:
            value = self.weights[name]
            self.constants[name] = self.constant(value[None, :] if row else value)
        return self.constants[name]

    def binary(self, lhs, rhs, op):
        return self.net.add_elementwise(lhs, rhs, op).get_output(0)

    def reshape(self, value, shape, *, before=None, after=None):
        layer = self.net.add_shuffle(value)
        if before is not None:
            layer.first_transpose = before
        layer.reshape_dims = shape
        if after is not None:
            layer.second_transpose = after
        return layer.get_output(0)

    def concat(self, values, axis):
        layer = self.net.add_concatenation(values)
        layer.axis = axis
        return layer.get_output(0)

    def gather(self, value, indices, axis=0):
        return self.net.add_gather(value, indices, axis).get_output(0)

    def matmul(self, lhs, rhs, *, transpose=False):
        return self.net.add_matrix_multiply(
            lhs, MM.NONE, rhs, MM.TRANSPOSE if transpose else MM.NONE
        ).get_output(0)

    def linear(self, value, name):
        value = self.matmul(value, self.weight(f"{name}.weight"), transpose=True)
        return self.binary(value, self.weight(f"{name}.bias", row=True), EW.SUM)

    def cast(self, value, dtype):
        return value if value.dtype == dtype else self.net.add_cast(value, dtype).get_output(0)

    def norm(self, hidden, name):
        # Layer-norm statistics stay FP32 in an fp16 engine.
        layer = self.net.add_normalization(
            self.cast(hidden, trt.float32),
            self.constant(self.weights[f"{name}.weight"][None, :], np.float32),
            self.constant(self.weights[f"{name}.bias"][None, :], np.float32),
            1 << 1,
        )
        layer.epsilon = 1e-5
        return self.cast(layer.get_output(0), self.trt_dtype)

    def residual(self, hidden, result, name):
        return self.norm(self.binary(hidden, result, EW.SUM), name)

    def feed_forward(self, hidden, name):
        value = self.linear(hidden, f"{name}.feed_forward.intermediate")
        divided = self.binary(value, self.constant([[math.sqrt(0.5)]]), EW.PROD)
        erf = self.net.add_unary(divided, trt.UnaryOperation.ERF).get_output(0)
        cdf = self.binary(
            self.constant([[0.5]]), self.binary(self.constant([[1.0]]), erf, EW.SUM), EW.PROD
        )
        value = self.linear(self.binary(value, cdf, EW.PROD), f"{name}.feed_forward.output")
        return self.residual(hidden, value, f"{name}.feed_forward_layer_norm")

    def project(self, hidden, prefix, projection, heads):
        depth = self.cfg.width // heads
        value = self.linear(hidden, f"{prefix}.{projection}_proj")
        if projection == "query":
            value = self.binary(value, self.constant([[1.0 / math.sqrt(depth)]]), EW.PROD)
        return self.reshape(value, (-1, heads, depth), after=(1, 0, 2))

    def mix(self, query, key, value, prefix, *, valid=None, bias=None):
        scores = self.matmul(query, key, transpose=True)
        if bias is not None:
            scores = self.binary(scores, bias, EW.SUM)
        if valid is not None:
            scores = self.net.add_select(
                valid, scores, self.constant([[[-np.finfo(self.dtype).max]]])
            ).get_output(0)
        probabilities = self.net.add_softmax(scores)
        probabilities.axes = 1 << 2
        context = self.matmul(probabilities.get_output(0), value)
        merged = self.reshape(context, (-1, self.cfg.width), before=(1, 0, 2))
        return self.linear(merged, f"{prefix}.out_proj")

    def attention(self, query_hidden, memory, prefix, heads, valid):
        query = self.project(query_hidden, prefix, "query", heads)
        key = self.project(memory, prefix, "key", heads)
        value = self.project(memory, prefix, "value", heads)
        result = self.mix(query, key, value, prefix, valid=valid)
        return self.residual(query_hidden, result, f"{prefix}_layer_norm")

    def position_embedding(self, positions, tower):
        table = self.weight(f"prophetnet.{tower}.position_embeddings.weight")
        return self.gather(table, positions)

    def relative_lookup(self, positions, last):
        table = self.constant(
            [
                relative_bucket(d, self.cfg.buckets, self.cfg.max_distance)
                for d in range(self.cfg.capacity + 1)
            ],
            np.int32,
        )
        rows = self.reshape(positions, (-1, 1))
        columns = self.reshape(positions, (1, -1))
        distances = self.binary(rows, columns, EW.SUB)
        valid = self.net.add_unary(
            self.binary(distances, self.constant([[0]], np.int32), EW.LESS), trt.UnaryOperation.NOT
        )
        valid = self.add_head_axis(valid.get_output(0))
        distances = self.binary(distances, self.constant([[0]], np.int32), EW.MAX)
        main = self.gather(table, distances)
        next_position = self.binary(last, self.constant([2], np.int32), EW.SUM)
        predict = self.gather(table, self.binary(next_position, positions, EW.SUB))
        predict = self.reshape(self.concat([predict, self.constant([0], np.int32)], 0), (1, -1))
        # Element gather indexes each head and query independently.
        return (
            valid,
            self.expand_indices(main),
            self.expand_indices(predict),
            next_position,
        )

    def add_head_axis(self, values):
        # Insert the head axis without flattening the two dynamic dimensions.
        layer = self.net.add_shuffle(values)
        dims = self.net.add_cast(self.net.add_shape(values).get_output(0), trt.int32).get_output(0)
        layer.set_input(1, self.concat([self.constant([1], np.int32), dims], 0))
        return layer.get_output(0)

    def expand_indices(self, values):
        value = self.add_head_axis(values)
        return (
            self.concat([value] * self.cfg.decoder_heads, 0)
            if self.cfg.decoder_heads > 1
            else value
        )

    def relative_bias(self, hidden, prefix, indices):
        values = self.linear(hidden, f"{prefix}.relative_pos_embeddings")
        values = self.reshape(
            values, (-1, self.cfg.buckets, self.cfg.decoder_heads), after=(2, 0, 1)
        )
        layer = self.net.add_gather_v2(values, indices, trt.GatherMode.ELEMENT)
        layer.axis = 2
        return layer.get_output(0)

    def ngram(self, main, prediction, prefix, causal, main_indices, predict_indices):
        heads = self.cfg.decoder_heads
        q = self.project(main, prefix, "query", heads)
        k = self.project(main, prefix, "key", heads)
        v = self.project(main, prefix, "value", heads)
        pq = self.project(prediction, prefix, "query", heads)
        pk = self.concat([k, self.project(prediction, prefix, "key", heads)], 1)
        pv = self.concat([v, self.project(prediction, prefix, "value", heads)], 1)
        main_bias = self.relative_bias(main, prefix, main_indices)
        predict_bias = self.relative_bias(prediction, prefix, predict_indices)
        main_out = self.mix(q, k, v, prefix, valid=causal, bias=main_bias)
        predict_out = self.mix(pq, pk, pv, prefix, bias=predict_bias)
        return (
            self.residual(main, main_out, f"{prefix}_layer_norm"),
            self.residual(prediction, predict_out, f"{prefix}_layer_norm"),
        )


def build_engine(
    config: Config, weights: dict, tower: str, verbose: bool, precision: str = "fp32"
) -> bytes:
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    # Level 3 makes the fp16 decoder about 1.2x faster than level 1; FP32 gains nothing.
    options.builder_optimization_level = 3 if precision == "fp16" else 1
    options.clear_flag(trt.BuilderFlag.TF32)
    options.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    profile = builder.create_optimization_profile()
    graph = Graph(network, weights, config, precision)

    def input_tensor(name, dtype, shape):
        value = network.add_input(name, dtype, shape)
        if value is None:
            raise RuntimeError(f"TensorRT rejected ProphetNet input {name}")
        if -1 in shape:
            extents = tuple(
                tuple(n if d == -1 else d for d in shape)
                for n in (1, min(32, config.capacity), config.capacity)
            )
            profile.set_shape(name, *extents)
            if tuple(tuple(d) for d in profile.get_shape(name)) != extents:
                raise RuntimeError(f"TensorRT rejected ProphetNet profile for {name}")
        return value

    ids = input_tensor("ids", trt.int32, (-1,))
    positions = input_tensor("positions", trt.int32, (-1,))
    source_mask = input_tensor("source_mask", trt.int32, (-1,))
    source_visible = graph.reshape(
        network.add_cast(source_mask, trt.bool).get_output(0), (1, 1, -1)
    )
    words = graph.gather(graph.weight(EMBED), ids)
    pos_embed = graph.position_embedding(positions, tower)
    norm = f"prophetnet.{tower}.embeddings_layer_norm"
    main = graph.residual(words, pos_embed, norm)
    if tower == "encoder":
        for idx in range(config.encoder_layers):
            prefix = f"prophetnet.encoder.layers.{idx}"
            main = graph.attention(
                main, main, f"{prefix}.self_attn", config.encoder_heads, source_visible
            )
            main = graph.feed_forward(main, prefix)
        output, name = main, "encoder_hidden"
    else:
        # Engine inputs and outputs stay FP32, so the runtime is the same for every precision.
        memory = graph.cast(
            input_tensor("encoder_hidden", trt.float32, (-1, config.width)), graph.trt_dtype
        )
        last = input_tensor("last_row", trt.int32, (1,))
        causal, mb, pb, next_position = graph.relative_lookup(positions, last)
        ngram = graph.constant(weights["prophetnet.decoder.ngram_embeddings.weight"][-1:, :])
        prediction = graph.residual(ngram, graph.position_embedding(next_position, tower), norm)
        for idx in range(config.decoder_layers):
            prefix = f"prophetnet.decoder.layers.{idx}"
            main, prediction = graph.ngram(main, prediction, f"{prefix}.self_attn", causal, mb, pb)
            prediction = graph.attention(
                prediction, memory, f"{prefix}.cross_attn", config.decoder_heads, source_visible
            )
            prediction = graph.feed_forward(prediction, prefix)
            if idx + 1 < config.decoder_layers:
                main = graph.attention(
                    main, memory, f"{prefix}.cross_attn", config.decoder_heads, source_visible
                )
                main = graph.feed_forward(main, prefix)
        output, name = graph.matmul(prediction, graph.weight(EMBED), transpose=True), "logits"

    output = graph.cast(output, trt.float32)
    output.name = name
    network.mark_output(output)
    if options.add_optimization_profile(profile) != 0:
        raise RuntimeError("TensorRT rejected the ProphetNet optimization profile")
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError(f"TensorRT failed to build the ProphetNet {tower}")
    return bytes(plan)
