# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed fp16 or FP32 VisualBERT graph; layer norms take float32 statistics."""

import math

import numpy as np
import tensorrt as trt

from .support import PRECISIONS

# Additive attention bias for masked keys in an fp16 graph. The runtime sends the float32
# lowest value, which fp16 cannot hold; exp(-10000) is already zero in both types.
_FP16_MASK_FLOOR = -1.0e4


class Graph:
    def __init__(self, network, config, weights, precision="fp32", quant_ctx=None):
        if precision not in PRECISIONS:
            raise ValueError(f"VisualBERT builds precision {PRECISIONS}, got {precision!r}")
        self.network = network
        self.config = config
        self.weights = weights
        self.constants = []
        # Network precision of the embeddings, residual stream, attention, projections and
        # heads. Layer norms take their statistics in float32; inputs and outputs stay float32.
        self.np_dtype = np.float16 if precision == "fp16" else np.float32
        self.dtype = trt.float16 if precision == "fp16" else trt.float32
        self.quant_ctx = quant_ctx

    def constant(self, values, dtype=None):
        # TensorRT borrows the constant backing storage through build.
        array = np.ascontiguousarray(values, dtype=self.np_dtype if dtype is None else dtype)
        self.constants.append(array)
        return self.network.add_constant(array.shape, array).get_output(0)

    def cast(self, x, dtype):
        return x if x.dtype == dtype else self.network.add_cast(x, dtype).get_output(0)

    def parameter(self, name, shape, *, broadcast=False, dtype=None):
        tensor = self.weights.get(name)
        if tensor is None or tuple(tensor.shape) != shape or not tensor.is_floating_point():
            raise ValueError(f"Expected VisualBERT checkpoint tensor {name} with shape {shape}")
        array = tensor.detach().float().numpy()
        if not np.isfinite(array).all():
            raise ValueError(f"Nonfinite VisualBERT checkpoint tensor: {name}")
        return self.constant(array[None, :] if broadcast else array, dtype)

    def add(self, x, y):
        return self.network.add_elementwise(x, y, trt.ElementWiseOperation.SUM).get_output(0)

    def multiply(self, x, y):
        return self.network.add_elementwise(x, y, trt.ElementWiseOperation.PROD).get_output(0)

    def matmul(self, x, y, *, transpose_rhs=False):
        rhs = trt.MatrixOperation.TRANSPOSE if transpose_rhs else trt.MatrixOperation.NONE
        return self.network.add_matrix_multiply(x, trt.MatrixOperation.NONE, y, rhs).get_output(0)

    def quantized_input(self, x, names):
        if self.quant_ctx is None:
            return None
        return self.quant_ctx.quantize_input(self.network, x, names)

    def linear(self, x, name, width, quantized=None):
        if self.quant_ctx is not None and self.quant_ctx.should_quantize(name):
            # ``quantized`` is the Quantize/Dequantize output shared by projections of ``x``.
            if quantized is None:
                quantized = self.quantized_input(x, [name])
            product = self.cast(self.quant_ctx.matmul(self.network, quantized, name), self.dtype)
            return self.add(product, self.parameter(f"{name}.bias", (width,), broadcast=True))
        matrix = self.parameter(f"{name}.weight", (width, x.shape[-1]))
        bias = self.parameter(f"{name}.bias", (width,), broadcast=True)
        return self.add(self.matmul(x, matrix, transpose_rhs=True), bias)

    def layer_norm(self, x, name):
        shape = (self.config.hidden,)
        scale = self.parameter(f"{name}.weight", shape, broadcast=True, dtype=np.float32)
        bias = self.parameter(f"{name}.bias", shape, broadcast=True, dtype=np.float32)
        norm = self.network.add_normalization_v2(self.cast(x, trt.float32), scale, bias, 1 << 1)
        norm.epsilon = self.config.epsilon
        return self.cast(norm.get_output(0), self.dtype)

    def gelu(self, x):
        scaled = self.multiply(x, self.constant([[math.sqrt(0.5)]]))
        erf = self.network.add_unary(scaled, trt.UnaryOperation.ERF).get_output(0)
        return self.multiply(self.multiply(x, self.constant([[0.5]])), self.add(erf, self.constant([[1.0]])))

    def gather(self, table, ids):
        return self.network.add_gather(table, ids, 0).get_output(0)

    def embeddings(self, token_ids, text_segments, position_ids, regions, region_segments, alignment):
        prefix = "visual_bert.embeddings"
        config = self.config
        hidden = config.hidden
        words = self.parameter(f"{prefix}.word_embeddings.weight", (config.vocab, hidden))
        text_types = self.parameter(f"{prefix}.token_type_embeddings.weight", (config.type_vocab, hidden))
        text_positions = self.parameter(f"{prefix}.position_embeddings.weight", (config.positions, hidden))
        position_rows = self.gather(text_positions, position_ids)
        text = self.add(self.add(self.gather(words, token_ids), self.gather(text_types, text_segments)), position_rows)

        visual_types = self.parameter(f"{prefix}.visual_token_type_embeddings.weight", (config.type_vocab, hidden))
        visual_positions = self.parameter(f"{prefix}.visual_position_embeddings.weight", (config.positions, hidden))
        visual_zero = self.network.add_slice(visual_positions, (0, 0), (1, hidden), (1, 1)).get_output(0)
        # Each row has normalized counts for the valid aligned text positions.
        # Rows with no alignment contribute zero.
        region_positions = self.add(self.matmul(self.cast(alignment, self.dtype), position_rows), visual_zero)
        regions = self.cast(regions, self.dtype)
        visual = self.add(self.linear(regions, f"{prefix}.visual_projection", hidden), region_positions)
        visual = self.add(visual, self.gather(visual_types, region_segments))
        combined = self.network.add_concatenation((text, visual))
        combined.axis = 0
        return self.layer_norm(combined.get_output(0), f"{prefix}.LayerNorm")

    def attention(self, x, prefix, mask):
        config = self.config
        head_width = config.hidden // config.heads
        heads = []
        names = [f"{prefix}.self.{name}" for name in ("query", "key", "value")]
        shared = self.quantized_input(x, names)
        for name in names:
            projected = self.linear(x, name, config.hidden, shared)
            split = self.network.add_shuffle(projected)
            split.reshape_dims = (-1, config.heads, head_width)
            split.second_transpose = (1, 0, 2)
            heads.append(split.get_output(0))
        query, key, value = heads
        scores = self.matmul(query, key, transpose_rhs=True)
        scores = self.multiply(scores, self.constant([[[1 / math.sqrt(head_width)]]]))
        distribution = self.network.add_softmax(self.add(scores, mask))
        distribution.axes = 1 << 2
        context = self.matmul(distribution.get_output(0), value)
        merge = self.network.add_shuffle(context)
        merge.first_transpose = (1, 0, 2)
        merge.reshape_dims = (-1, config.hidden)
        return self.linear(merge.get_output(0), f"{prefix}.output.dense", config.hidden)

    def encoder_layer(self, x, index, mask):
        prefix = f"visual_bert.encoder.layer.{index}"
        attended = self.attention(x, f"{prefix}.attention", mask)
        x = self.layer_norm(self.add(x, attended), f"{prefix}.attention.output.LayerNorm")
        feed_forward = self.gelu(self.linear(x, f"{prefix}.intermediate.dense", self.config.intermediate))
        projected = self.linear(feed_forward, f"{prefix}.output.dense", self.config.hidden)
        return self.layer_norm(self.add(x, projected), f"{prefix}.output.LayerNorm")

    def populate(self):
        add = self.network.add_input
        ids = add("input_ids", trt.int32, (-1,))
        text_segments = add("text_segment_ids", trt.int32, (-1,))
        position_ids = add("position_ids", trt.int32, (-1,))
        regions = add("region_features", trt.float32, (-1, self.config.visual_width))
        region_segments = add("region_segment_ids", trt.int32, (-1,))
        alignment = add("alignment", trt.float32, (-1, -1))
        mask = add("attention_bias", trt.float32, (1, 1, -1))
        if self.dtype != trt.float32:
            floor = self.constant([[[_FP16_MASK_FLOOR]]], np.float32)
            clamped = self.network.add_elementwise(mask, floor, trt.ElementWiseOperation.MAX)
            mask = self.cast(clamped.get_output(0), self.dtype)
        x = self.embeddings(ids, text_segments, position_ids, regions, region_segments, alignment)
        for index in range(self.config.layers):
            x = self.encoder_layer(x, index, mask)

        first = self.network.add_slice(x, (0, 0), (1, self.config.hidden), (1, 1)).get_output(0)
        pooled = self.linear(first, "visual_bert.pooler.dense", self.config.hidden)
        pooler_activation = self.network.add_activation(pooled, trt.ActivationType.TANH)
        relations = self.linear(pooler_activation.get_output(0), "cls.seq_relationship", 2)

        prefix = "cls.predictions"
        transformed = self.gelu(self.linear(x, f"{prefix}.transform.dense", self.config.hidden))
        transformed = self.layer_norm(transformed, f"{prefix}.transform.LayerNorm")
        token_logits = self.linear(transformed, f"{prefix}.decoder", self.config.vocab)
        for output, name in ((token_logits, "token_logits"), (relations, "relation_logits")):
            output = self.cast(output, trt.float32)
            output.name = name
            self.network.mark_output(output)


def build_plan(config, weights, text_limit, region_limit, *, precision="fp32", quant_ctx=None, verbose):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    # Level 3 makes the fp16 engine up to 1.27x faster; FP32 keeps the level it was tuned at.
    options.builder_optimization_level = 1 if precision == "fp32" else 3
    options.clear_flag(trt.BuilderFlag.TF32)
    options.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1024**3)
    if quant_ctx is not None:
        if precision != "fp16":
            raise ValueError("VisualBERT FP8 needs precision fp16")
        quant_ctx.configure_build(options)
    graph = Graph(network, config, weights, precision, quant_ctx)
    graph.populate()
    profile = builder.create_optimization_profile()
    text_opt = min(32, text_limit)
    region_opt = min(36, region_limit)
    bounds = {
        "input_ids": ((1,), (text_opt,), (text_limit,)),
        "text_segment_ids": ((1,), (text_opt,), (text_limit,)),
        "position_ids": ((1,), (text_opt,), (text_limit,)),
        "region_features": ((1, config.visual_width), (region_opt, config.visual_width), (region_limit, config.visual_width)),
        "region_segment_ids": ((1,), (region_opt,), (region_limit,)),
        "alignment": ((1, 1), (region_opt, text_opt), (region_limit, text_limit)),
        "attention_bias": ((1, 1, 2), (1, 1, text_opt + region_opt), (1, 1, text_limit + region_limit)),
    }
    for name, shapes in bounds.items():
        profile.set_shape(name, *shapes)
    if options.add_optimization_profile(profile) < 0:
        raise RuntimeError("Unable to add the VisualBERT optimization profile")
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError("TensorRT could not build the VisualBERT plan")
    return bytes(plan)
