# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native causal Llama decoder with PaddleOCR image-row substitution."""

import numpy as np
import tensorrt as trt

from . import graph as g


def build_decoder(weights, cfg, length, verbose=False, *, precision="fp32"):
    """Decoder in ``precision``; RMS-norm statistics, rotary angles and the mask stay float32.

    The engine reads float32 image rows and writes float32 logits for every precision.
    """
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    dtype = g.PRECISIONS[precision]
    width = cfg["hidden_size"]
    heads = cfg["num_attention_heads"]
    kv_heads = cfg["num_key_value_heads"]
    dim = cfg["head_dim"]

    def const(value, shape=None, typed=False):
        """A float32 constant, or one in the compute type when ``typed``."""
        value = np.asarray(value, dtype=np.float32)
        shape = tuple(value.shape) if shape is None else shape
        return g.add_constant(net, shape, value, dtype=dtype if typed else np.float32)

    def cast(x, to=None):
        return g.cast(net, x, dtype if to is None else to)

    def op(left, right, kind):
        return net.add_elementwise(left, right, kind).get_output(0)

    def add(left, right):
        return op(left, right, trt.ElementWiseOperation.SUM)

    def mul(left, right):
        return op(left, right, trt.ElementWiseOperation.PROD)

    def linear(x, key):
        value = weights[key + ".weight"]
        return net.add_matrix_multiply(
            x, trt.MatrixOperation.NONE, const(value, typed=True), trt.MatrixOperation.TRANSPOSE
        ).get_output(0)

    def norm(x, key):
        x = cast(x, trt.float32)
        square = mul(x, x)
        mean = net.add_reduce(square, trt.ReduceOperation.AVG, 2, True).get_output(0)
        rsqrt = net.add_unary(
            add(mean, const(np.array([[cfg["rms_norm_eps"]]]))), trt.UnaryOperation.SQRT
        ).get_output(0)
        return cast(
            mul(
                op(x, rsqrt, trt.ElementWiseOperation.DIV),
                const(weights[key + ".weight"], (1, width)),
            )
        )

    frequencies = 1 / (cfg["rope_theta"] ** (np.arange(0, dim, 2, dtype=np.float32) / dim))
    position_ids = net.add_input("position_ids", trt.int32, (3, length))
    cosines, sines = [], []
    offset = 0
    for axis, section in enumerate(cfg["mrope_section"]):
        positions = net.add_slice(position_ids, (axis, 0), (1, length), (1, 1)).get_output(0)
        positions = net.add_cast(positions, trt.float32).get_output(0)
        reshaped = net.add_shuffle(positions)
        reshaped.reshape_dims = (length, 1)
        angles = mul(
            reshaped.get_output(0),
            const(frequencies[offset : offset + section].reshape(1, section)),
        )
        cosines.append(net.add_unary(angles, trt.UnaryOperation.COS).get_output(0))
        sines.append(net.add_unary(angles, trt.UnaryOperation.SIN).get_output(0))
        offset += section
    tables = []
    for parts in (cosines, sines):
        joined = net.add_concatenation(parts)
        joined.axis = 1
        repeated = net.add_concatenation([joined.get_output(0), joined.get_output(0)])
        repeated.axis = 1
        reshaped = net.add_shuffle(repeated.get_output(0))
        reshaped.reshape_dims = (1, 1, length, dim)
        tables.append(cast(reshaped.get_output(0)))
    cosine, sine = tables

    def split(x, nheads):
        layer = net.add_shuffle(x)
        layer.reshape_dims = (1, length, nheads, dim)
        layer.second_transpose = (0, 2, 1, 3)
        return layer.get_output(0)

    def rope(x, nheads):
        first = net.add_slice(
            x, (0, 0, 0, 0), (1, nheads, length, dim // 2), (1, 1, 1, 1)
        ).get_output(0)
        second = net.add_slice(
            x, (0, 0, 0, dim // 2), (1, nheads, length, dim // 2), (1, 1, 1, 1)
        ).get_output(0)
        second = net.add_unary(second, trt.UnaryOperation.NEG).get_output(0)
        concat = net.add_concatenation([second, first])
        concat.axis = 3
        return add(mul(x, cosine), mul(concat.get_output(0), sine))

    ids = net.add_input("input_ids", trt.int32, (length,))
    valid = net.add_input("attention_mask", trt.int32, (length,))
    table = const(weights["model.embed_tokens.weight"], typed=True)
    hidden = net.add_gather(table, ids, 0).get_output(0)
    image_rows = cast(net.add_input("image_rows", trt.float32, (length, width)))
    image_mask = cast(net.add_input("image_mask", trt.float32, (length, 1)))
    hidden = add(
        mul(
            hidden, op(const(np.ones((1, 1)), typed=True), image_mask, trt.ElementWiseOperation.SUB)
        ),
        image_rows,
    )
    valid_float = net.add_cast(valid, trt.float32).get_output(0)
    mask = mul(
        op(const(np.ones(1)), valid_float, trt.ElementWiseOperation.SUB), const(np.array([-1e9]))
    )
    reshape = net.add_shuffle(mask)
    reshape.reshape_dims = (1, 1, 1, 1, length)
    mask = reshape.get_output(0)
    mask = add(
        mask,
        const(
            np.triu(np.full((length, length), -1e9, dtype=np.float32), k=1),
            (1, 1, 1, length, length),
        ),
    )
    if dtype != trt.float32:
        # -1e9 and its sums do not fit 16-bit types; any bias at or below -30000 still
        # gives masked scores a zero softmax weight.
        floor = const(np.full((1, 1, 1, 1, 1), -30000.0))
        mask = cast(op(mask, floor, trt.ElementWiseOperation.MAX))

    def grouped(x, groups):
        layer = net.add_shuffle(x)
        layer.reshape_dims = (1, kv_heads, groups, length, dim)
        return layer.get_output(0)

    for index in range(cfg["num_hidden_layers"]):
        prefix = f"model.layers.{index}"
        normalized = norm(hidden, prefix + ".input_layernorm")
        query = rope(split(linear(normalized, prefix + ".self_attn.q_proj"), heads), heads)
        key = rope(split(linear(normalized, prefix + ".self_attn.k_proj"), kv_heads), kv_heads)
        value = split(linear(normalized, prefix + ".self_attn.v_proj"), kv_heads)
        query = grouped(query, heads // kv_heads)
        key = grouped(key, 1)
        value = grouped(value, 1)
        scores = net.add_matrix_multiply(
            query, trt.MatrixOperation.NONE, key, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        scale = const(np.array([1 / np.sqrt(dim)]), (1, 1, 1, 1, 1), typed=True)
        scores = add(mul(scores, scale), mask)
        probability = net.add_softmax(scores)
        probability.axes = 16
        attended = net.add_matrix_multiply(
            probability.get_output(0), trt.MatrixOperation.NONE, value, trt.MatrixOperation.NONE
        ).get_output(0)
        reshape = net.add_shuffle(attended)
        reshape.first_transpose = (0, 3, 1, 2, 4)
        reshape.reshape_dims = (length, heads * dim)
        hidden = add(hidden, linear(reshape.get_output(0), prefix + ".self_attn.o_proj"))
        normalized = norm(hidden, prefix + ".post_attention_layernorm")
        gate = linear(normalized, prefix + ".mlp.gate_proj")
        gate = mul(gate, net.add_activation(gate, trt.ActivationType.SIGMOID).get_output(0))
        hidden = add(
            hidden,
            linear(
                mul(gate, linear(normalized, prefix + ".mlp.up_proj")), prefix + ".mlp.down_proj"
            ),
        )
    hidden = norm(hidden, "model.norm")
    last = net.add_input("last_index", trt.int32, (1,))
    selected = net.add_gather(hidden, last, 0).get_output(0)
    output = cast(linear(selected, "lm_head"), trt.float32)
    output.name = "logits"
    net.mark_output(output)
    plan = builder.build_serialized_network(net, options)
    if plan is None:
        raise RuntimeError("PaddleOCR decoder engine build failed")
    return bytes(plan)
