# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed video encoding and per-candidate scoring graphs.

The work precision is fp16 (default) or fp32. In fp16 the layer norms take their
statistics in fp32, and the embedding normalization, the cosine and the logit stay fp32.
"""

import math

import numpy as np
import tensorrt as trt

from . import config as c


class Graph:
    def __init__(self, network, weights, dtype=np.float32, quant=None):
        self.network = network
        self.weights = weights
        self.constants = []
        self.dtype = dtype
        self.quant = quant

    def constant(self, data, dtype=None):
        array = np.ascontiguousarray(data, dtype=self.dtype if dtype is None else dtype)
        self.constants.append(array)
        return self.network.add_constant(array.shape, array).get_output(0)

    def binary(self, left, right, op):
        return self.network.add_elementwise(left, right, op).get_output(0)

    def add(self, left, right):
        return self.binary(left, right, trt.ElementWiseOperation.SUM)

    def mul(self, left, right):
        return self.binary(left, right, trt.ElementWiseOperation.PROD)

    def scalar(self, value, rank, dtype=None):
        return self.constant(np.full((1,) * rank, value, dtype=np.float32), dtype=dtype)

    def cast(self, value, dtype):
        if value.dtype == dtype:
            return value
        return self.network.add_cast(value, dtype).get_output(0)

    def unary(self, value, op):
        return self.network.add_unary(value, op).get_output(0)

    def reduce(self, value, op, axis):
        return self.network.add_reduce(value, op, 1 << axis, True).get_output(0)

    def shuffle(self, value, shape, *, first=None, second=None):
        layer = self.network.add_shuffle(value)
        if first is not None:
            layer.first_transpose = first
        layer.reshape_dims = shape
        if second is not None:
            layer.second_transpose = second
        return layer.get_output(0)

    def rows(self, value, start, count):
        batch, _, width = value.shape
        return self.network.add_slice(value, (0, start, 0), (batch, count, width),
                                      (1, 1, 1)).get_output(0)

    def concat_rows(self, *values):
        layer = self.network.add_concatenation(list(values))
        layer.axis = 1
        return layer.get_output(0)

    def matmul(self, left, right, *, transpose=False):
        right_op = trt.MatrixOperation.TRANSPOSE if transpose else trt.MatrixOperation.NONE
        return self.network.add_matrix_multiply(
            left, trt.MatrixOperation.NONE, right, right_op).get_output(0)

    def linear(self, value, name, *, bias=True, transpose=True):
        matmul = self.quant.matmul(name) if self.quant is not None and transpose else None
        if matmul is not None:
            result = matmul(self.network, value)
        else:
            matrix_name = name + ".weight" if transpose else name
            matrix = self.constant(self.weights[matrix_name][None])
            result = self.matmul(value, matrix, transpose=transpose)
        if bias:
            result = self.add(result, self.constant(self.weights[name + ".bias"][None, None]))
        return result

    def norm(self, value, name):
        # The statistics are taken in fp32 whatever the work precision.
        source = self.cast(value, trt.float32)
        gamma = self.constant(self.weights[name + ".weight"][None, None], dtype=np.float32)
        beta = self.constant(self.weights[name + ".bias"][None, None], dtype=np.float32)
        layer = self.network.add_normalization(source, gamma, beta, 1 << 2)
        layer.epsilon = c.EPSILON
        return self.cast(layer.get_output(0), value.dtype)

    def quick_gelu(self, value):
        scaled = self.mul(value, self.scalar(1.702, 3))
        gate = self.network.add_activation(scaled, trt.ActivationType.SIGMOID)
        return self.mul(value, gate.get_output(0))

    def mlp(self, value, up, down):
        return self.linear(self.quick_gelu(self.linear(value, up)), down)

    def attention(self, query, source, name, heads, *, mask=None, cross=False):
        batch, query_rows, width = query.shape
        source_rows = source.shape[1]
        depth = width // heads

        def project(value, matrix, rows):
            projected = self.linear(value, name + "." + matrix, bias=not cross)
            return self.shuffle(projected, (batch, rows, heads, depth), second=(0, 2, 1, 3))

        q = project(query, "q_proj", query_rows)
        k = project(source, "k_proj", source_rows)
        v = project(source, "v_proj", source_rows)
        q = self.mul(q, self.scalar(depth ** -0.5, 4))
        logits = self.matmul(q, k, transpose=True)
        if mask is not None:
            logits = self.add(logits, mask)
        probs = self.network.add_softmax(logits)
        probs.axes = 1 << 3
        values = self.matmul(probs.get_output(0), v)
        merged = self.shuffle(values, (batch, query_rows, width), first=(0, 2, 1, 3))
        return self.linear(merged, name + (".proj" if cross else ".out_proj"))

    def encoder_attention(self, rows, prefix, heads, mask=None):
        normed = self.norm(rows, prefix + "layer_norm1")
        return self.add(rows, self.attention(normed, normed, prefix + "self_attn", heads, mask=mask))

    def encoder_mlp(self, rows, prefix):
        normed = self.norm(rows, prefix + "layer_norm2")
        return self.add(rows, self.mlp(normed, prefix + "mlp.fc1", prefix + "mlp.fc2"))

    def unit_vector(self, value):
        # Scale before squaring so the norm need not represent the original
        # vector's magnitude. The normalized dot product is float32 throughout.
        divisor = self.reduce(self.unary(value, trt.UnaryOperation.ABS),
                              trt.ReduceOperation.MAX, 2)
        scaled = self.binary(value, divisor, trt.ElementWiseOperation.DIV)
        squared = self.reduce(self.mul(scaled, scaled), trt.ReduceOperation.SUM, 2)
        length = self.unary(squared, trt.UnaryOperation.SQRT)
        return self.binary(scaled, length, trt.ElementWiseOperation.DIV)

    def output(self, value, name):
        value.name = name
        self.network.mark_output(value)


def _work_type(graph):
    return trt.float16 if graph.dtype == np.float16 else trt.float32


def _video(graph):
    network = graph.network
    frames = network.add_input("pixels", trt.float32, (c.FRAMES, 3, c.IMAGE, c.IMAGE))
    patch_weight = np.ascontiguousarray(
        graph.weights["vision_model.embeddings.patch_embedding.weight"], dtype=graph.dtype)
    graph.constants.append(patch_weight)
    convolution = network.add_convolution_nd(
        graph.cast(frames, _work_type(graph)), c.VISION, (c.PATCH, c.PATCH),
        trt.Weights(patch_weight), trt.Weights())
    convolution.stride_nd = (c.PATCH, c.PATCH)
    patches = graph.shuffle(convolution.get_output(0), (c.FRAMES, c.VISION, c.PATCHES),
                            second=(0, 2, 1))
    cls = graph.constant(np.broadcast_to(graph.weights["vision_model.embeddings.class_embedding"],
                                         (c.FRAMES, 1, c.VISION)))
    rows = graph.concat_rows(cls, patches)
    positions = graph.constant(graph.weights["vision_model.embeddings.position_embedding.weight"][None])
    rows = graph.norm(graph.add(rows, positions), "vision_model.pre_layernorm")
    for index in range(c.LAYERS):
        prefix = f"vision_model.encoder.layers.{index}."
        messages = graph.linear(graph.rows(rows, 0, 1), prefix + "message_fc")
        messages = graph.shuffle(messages, (1, c.FRAMES, c.VISION))
        normed = graph.norm(messages, prefix + "message_ln")
        messages = graph.add(messages, graph.attention(normed, normed, prefix + "message_attn", 12))
        messages = graph.shuffle(messages, (c.FRAMES, 1, c.VISION))
        rows = graph.encoder_attention(graph.concat_rows(rows, messages), prefix, 12)
        rows = graph.encoder_mlp(graph.rows(rows, 0, c.PATCHES + 1), prefix)

    cls = graph.norm(graph.rows(rows, 0, 1), "vision_model.post_layernorm")
    frame_embeddings = graph.linear(cls, "visual_projection", bias=False)
    frame_embeddings = graph.shuffle(frame_embeddings, (1, c.FRAMES, c.EMBED))
    integrated = graph.add(frame_embeddings, graph.constant(graph.weights["mit.position_embedding"]))
    integrated = graph.encoder_attention(integrated, "mit.encoder.layers.0.", 8)
    integrated = graph.encoder_mlp(integrated, "mit.encoder.layers.0.")
    video = graph.reduce(graph.add(integrated, frame_embeddings), trt.ReduceOperation.AVG, 1)

    patches = graph.norm(graph.rows(rows, 1, c.PATCHES), "prompts_visual_layernorm")
    patches = graph.linear(patches, "prompts_visual_projection", bias=False, transpose=False)
    patches = graph.reduce(patches, trt.ReduceOperation.AVG, 0)
    graph.output(graph.unit_vector(graph.cast(video, trt.float32)), "video")
    graph.output(graph.cast(patches, trt.float32), "patches")


def _score(graph):
    network = graph.network
    ids = network.add_input("ids", trt.int32, (c.TOKENS,))
    eos = network.add_input("eos", trt.int32, (1,))
    video = network.add_input("video", trt.float32, (1, 1, c.EMBED))
    patches = graph.cast(network.add_input("patches", trt.float32, (1, c.PATCHES, c.EMBED)),
                         _work_type(graph))
    table = graph.constant(graph.weights["text_model.embeddings.token_embedding.weight"])
    rows = network.add_gather(table, ids, 0).get_output(0)
    rows = graph.shuffle(rows, (1, c.TOKENS, c.TEXT))
    rows = graph.add(rows, graph.constant(graph.weights["text_model.embeddings.position_embedding.weight"][None]))
    # Right padding cannot affect the causally masked pooled row.
    blocked = np.triu(np.ones((c.TOKENS, c.TOKENS), dtype=bool), k=1)
    mask = graph.constant(np.where(blocked, -np.inf, 0.0)[None, None])
    for index in range(c.LAYERS):
        prefix = f"text_model.encoder.layers.{index}."
        rows = graph.encoder_attention(rows, prefix, 8, mask)
        rows = graph.encoder_mlp(rows, prefix)
    pooled = network.add_gather(rows, eos, 1).get_output(0)
    text = graph.linear(graph.norm(pooled, "text_model.final_layer_norm"), "text_projection", bias=False)
    patches = graph.norm(patches, "prompts_generator.layernorm")
    prompt = text
    for index in range(c.PROMPT_LAYERS):
        prefix = f"prompts_generator.decoder.{index}."
        prompt = graph.add(prompt, graph.attention(graph.norm(prompt, prefix + "norm1"),
                                                   patches, prefix + "cross_attn", 8, cross=True))
        prompt = graph.add(prompt, graph.mlp(graph.norm(prompt, prefix + "norm3"),
                                           prefix + "mlp.0", prefix + "mlp.3"))
    gained = graph.mul(prompt, graph.constant(graph.weights["prompts_generator.alpha"][None, None]))
    text = graph.unit_vector(graph.cast(graph.add(text, gained), trt.float32))
    cosine = graph.matmul(video, text, transpose=True)
    log_scale = float(graph.weights["logit_scale"])
    if log_scale > math.log(float(np.finfo(np.float32).max)):
        raise ValueError("X-CLIP logit scale exceeds float32 range")
    scale = np.float32(math.exp(log_scale))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("X-CLIP logit scale must be finite and positive")
    logit = graph.mul(cosine, graph.scalar(scale, 3, dtype=np.float32))
    graph.output(graph.shuffle(logit, (1,)), "logit")


_DUAL_GEMM_KNOB = "peep:match_dual_gemm"


def build_plan(weights, *, video, verbose, precision="fp32", quant=None):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    if precision == "fp32":
        options.clear_flag(trt.BuilderFlag.TF32)
    if quant is not None:
        # Keep layer names so the plan inspector shows which kernels run.
        options.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
        if quant.has_fp8_weights and _DUAL_GEMM_KNOB in getattr(options, "all_build_routes", ""):
            # TensorRT's fused dual-GEMM kernel fails to compile with scalar-scale FP8.
            # The route is set only when this TensorRT build lists the knob.
            options.build_route = f"-{_DUAL_GEMM_KNOB}=off"
    graph = Graph(network, weights, np.float16 if precision == "fp16" else np.float32, quant)
    (_video if video else _score)(graph)
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        branch = "video" if video else "scoring"
        raise RuntimeError(f"X-CLIP {branch} engine build failed")
    return bytes(plan)
