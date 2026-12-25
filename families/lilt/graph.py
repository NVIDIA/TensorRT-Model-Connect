# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Generic TensorRT graph for LiLT's coupled text and layout streams.

The encoder runs in fp16 (default) or fp32. The projections, GELU, attention scores and softmax
run in the work precision; the embedding sums, the residual streams, the LayerNorms and the
``features`` output stay float32 at both precisions.
"""

import math

import numpy as np
import tensorrt as trt

# Work type and numpy storage type of the encoder constants per build precision.
PRECISIONS = {"fp16": (trt.float16, np.float16), "fp32": (trt.float32, np.float32)}


def encode(network, cfg, length, weights, precision="fp16"):
    """Return one float32 text feature row per position in the fixed document profile."""
    elem = trt.ElementWiseOperation
    mat = trt.MatrixOperation
    heads = cfg.num_attention_heads
    work, work_numpy = PRECISIONS[precision]

    def constant(value, dtype=np.float32):
        value = np.ascontiguousarray(value, dtype=dtype)
        return network.add_constant(value.shape, value).get_output(0)

    def scalar(value, rank, dtype=np.float32):
        return constant(np.full((1,) * rank, value), dtype)

    def cast(value, dtype):
        # Always add the cast: TensorRT removes a cast to the same type.
        return network.add_cast(value, dtype).get_output(0)

    def binary(left, right, op):
        return network.add_elementwise(left, right, op).get_output(0)

    def add(left, right):
        return binary(left, right, elem.SUM)

    def scale(value, factor):
        """``value * factor`` for a work-type ``value``."""
        return binary(value, scalar(factor, len(value.shape), work_numpy), elem.PROD)

    def reshape(value, shape, *, before=None, after=None):
        layer = network.add_shuffle(value)
        if before is not None:
            layer.first_transpose = before
        layer.reshape_dims = shape
        if after is not None:
            layer.second_transpose = after
        return layer.get_output(0)

    def multiply(left, right, transpose_right=False):
        op = mat.TRANSPOSE if transpose_right else mat.NONE
        return network.add_matrix_multiply(left, mat.NONE, right, op).get_output(0)

    def linear(value, name, dtype=work_numpy):
        """``value @ weight.T + bias`` with the input cast to numpy type ``dtype``."""
        value = cast(value, work if dtype == work_numpy else trt.float32)
        weight = constant(weights[f"{name}.weight"], dtype)
        projected = multiply(value, weight, transpose_right=True)
        return add(projected, constant(weights[f"{name}.bias"][None, :], dtype))

    def normalize(value, name):
        """Float32 LayerNorm of a float32 residual stream."""
        gamma = constant(weights[f"{name}.weight"][None, :])
        beta = constant(weights[f"{name}.bias"][None, :])
        layer = network.add_normalization_v2(value, gamma, beta, 1 << 1)
        layer.epsilon = cfg.layer_norm_eps
        return layer.get_output(0)

    def residual(value, update):
        """Add a work-type update to a float32 residual stream."""
        return add(value, cast(update, trt.float32))

    def gather(name, ids, dtype=np.float32):
        """Float32 rows of an embedding table that is stored as ``dtype``."""
        table = constant(weights[f"{name}.weight"], dtype)
        return cast(network.add_gather(table, ids, 0).get_output(0), trt.float32)

    def gelu(value):
        erf = network.add_unary(scale(value, math.sqrt(0.5)), trt.UnaryOperation.ERF)
        cdf = scale(add(erf.get_output(0), scalar(1, 2, work_numpy)), 0.5)
        return binary(value, cdf, elem.PROD)

    def attention_inputs(value, prefix):
        head_width = value.shape[1] // heads
        return [
            reshape(
                linear(value, f"{prefix}{name}"),
                (length, heads, head_width),
                after=(1, 0, 2),
            )
            for name in ("query", "key", "value")
        ]

    def attention_scores(query, key):
        # Scale the query before multiplying and accumulating the two streams.
        return multiply(scale(query, query.shape[-1] ** -0.5), key, transpose_right=True)

    def update(value, attended, prefix, stream):
        width = value.shape[1]
        context = reshape(attended, (length, width), before=(1, 0, 2))
        projection = f"{prefix}.attention.{stream}output"
        value = normalize(
            residual(value, linear(context, f"{projection}.dense")), f"{projection}.LayerNorm"
        )
        expanded = gelu(linear(value, f"{prefix}.{stream}intermediate.dense"))
        output = f"{prefix}.{stream}output"
        return normalize(
            residual(value, linear(expanded, f"{output}.dense")), f"{output}.LayerNorm"
        )

    ids = network.add_input("input_ids", trt.int32, (length,))
    positions = network.add_input("position_ids", trt.int32, (length,))
    layout_ids = network.add_input("layout_indices", trt.int32, (length, 6))
    mask = network.add_input("attention_mask", trt.int32, (length,))
    valid = binary(reshape(mask, (1, 1, length)), constant([[[1]]], np.int32), elem.EQUAL)

    text = add(
        gather("embeddings.word_embeddings", ids, work_numpy),
        constant(weights["embeddings.token_type_embeddings.weight"]),
    )
    text = normalize(
        add(text, gather("embeddings.position_embeddings", positions)), "embeddings.LayerNorm"
    )
    spatial = []
    for column, axis in enumerate("xyxyhw"):
        indices = network.add_slice(layout_ids, (0, column), (length, 1), (1, 1)).get_output(0)
        spatial.append(
            gather(f"layout_embeddings.{axis}_position_embeddings", reshape(indices, (length,)))
        )
    concat = network.add_concatenation(spatial)
    concat.axis = 1
    layout = linear(concat.get_output(0), "layout_embeddings.box_linear_embeddings", np.float32)
    layout_positions = gather("layout_embeddings.box_position_embeddings", positions)
    layout = normalize(add(layout, layout_positions), "layout_embeddings.LayerNorm")

    for index in range(cfg.num_hidden_layers):
        layer = f"encoder.layer.{index}"
        query, key, value = attention_inputs(text, f"{layer}.attention.self.")
        layout_query, layout_key, layout_value = attention_inputs(
            layout, f"{layer}.attention.self.layout_"
        )
        scores = add(attention_scores(query, key), attention_scores(layout_query, layout_key))
        masked = scalar(float("-inf"), 3, work_numpy)
        scores = network.add_select(valid, scores, masked).get_output(0)
        softmax = network.add_softmax(scores)
        softmax.axes = 1 << 2
        probabilities = softmax.get_output(0)
        text = update(text, multiply(probabilities, value), layer, "")
        if index + 1 < cfg.num_hidden_layers:
            layout = update(layout, multiply(probabilities, layout_value), layer, "layout_")

    return text
