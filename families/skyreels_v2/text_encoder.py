# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SkyReels V2 UMT5 prompt embeddings."""

import math

import numpy as np
import tensorrt as trt

from .checkpoint import NORM_EPS, TEXT_DIM
from .graph import Graph
from .position import umt5_buckets
from .profile import TEXT_LENGTH
from .weights import open_shards, text_shapes


def _gelu_new_bf16(graph, tensor):
    """UMT5's staged BF16 GELU with a bounded tanh polynomial."""
    x = graph.cast(tensor, trt.float32)

    def rounded(value):
        return graph.cast(graph.cast(value, trt.bfloat16), trt.float32)

    # Outside [-8, 8] the inner tanh already rounds to ±1. Bound the
    # polynomial input before cubing and preserve x for the outer product.
    bounded = graph.binary(x, graph.scalar(-8.0, 2), trt.ElementWiseOperation.MAX)
    bounded = graph.binary(bounded, graph.scalar(8.0, 2), trt.ElementWiseOperation.MIN)
    cube = rounded(graph.product(graph.product(bounded, bounded), bounded))
    cubic_term = rounded(graph.product(cube, graph.scalar(0.044715, 2)))
    polynomial = rounded(graph.add(bounded, cubic_term))
    argument = rounded(graph.product(polynomial, graph.scalar(math.sqrt(2.0 / math.pi), 2)))
    tanh = rounded(graph.activate(argument, trt.ActivationType.TANH))
    shifted = rounded(graph.add(graph.scalar(1.0, 2), tanh))
    half = rounded(graph.product(x, graph.scalar(0.5, 2)))
    return rounded(graph.product(half, shifted))


def _attention_values(graph, q, k, v, bias, mask):
    # UMT5 projects into heads with the training scale already in its weights.
    # QK, softmax and probability–value reductions use FP32.
    logits = graph.matmul(graph.cast(q, trt.float32), graph.cast(k, trt.float32), transpose=True)
    # The reference loads the learned position bias as BF16. Preserve
    # that parameter rounding, then combine it with FP32 logits.
    bias = graph.cast(graph.cast(bias, trt.bfloat16), trt.float32)
    logits = graph.add(logits, bias)
    masked = graph.net.add_select(mask, logits, graph.scalar(-np.finfo(np.float32).max, 4))
    softmax = graph.net.add_softmax(masked.get_output(0))
    softmax.axes = 1 << 3
    return graph.matmul(softmax.get_output(0), graph.cast(v, trt.float32))


def _attention(graph, hidden, mask, buckets, param, prefix):
    seq = TEXT_LENGTH
    heads = 64
    dim = 64
    q, k, v = [
        graph.reshape(
            graph.linear(hidden, param(f"{prefix}.{projection}.weight")),
            (1, seq, heads, dim),
            after=[0, 2, 1, 3],
        )
        for projection in ("q", "k", "v")
    ]
    bias = graph.constant(param(f"{prefix}.relative_attention_bias.weight"))
    bias = graph.net.add_gather(bias, buckets, 0).get_output(0)
    bias = graph.reshape(bias, (1, seq, seq, heads), after=[0, 3, 1, 2])
    result = _attention_values(graph, q, k, v, bias, mask)
    rows = graph.reshape(result, (seq, TEXT_DIM), before=[0, 2, 1, 3])
    return graph.linear(rows, param(f"{prefix}.o.weight"))


def _add_residual(graph, hidden, update):
    return graph.cast(
        graph.add(graph.cast(hidden, trt.float32), graph.cast(update, trt.float32)),
        trt.bfloat16,
    )


def _build(param, verbose):
    graph = Graph(verbose=verbose)
    input_ids = graph.net.add_input("input_ids", trt.int32, (1, TEXT_LENGTH))
    bits = graph.net.add_input("attention_mask", trt.int32, (1, TEXT_LENGTH))
    mask = graph.reshape(graph.cast(bits, trt.bool), (1, 1, 1, TEXT_LENGTH))
    embedding = graph.constant(param("shared.weight"), trt.bfloat16)
    rows = graph.net.add_gather(embedding, input_ids, 0).get_output(0)
    hidden = graph.reshape(rows, (TEXT_LENGTH, TEXT_DIM))
    buckets = graph.constant(umt5_buckets(), trt.int32)

    for index in range(24):
        prefix = f"encoder.block.{index}.layer"
        normed = graph.rms_norm(hidden, param(f"{prefix}.0.layer_norm.weight"), NORM_EPS)
        attn = _attention(graph, normed, mask, buckets, param, f"{prefix}.0.SelfAttention")
        hidden = _add_residual(graph, hidden, attn)
        normed = graph.rms_norm(hidden, param(f"{prefix}.1.layer_norm.weight"), NORM_EPS)
        ffn = f"{prefix}.1.DenseReluDense"
        gate = graph.linear(normed, param(f"{ffn}.wi_0.weight"))
        value = graph.linear(normed, param(f"{ffn}.wi_1.weight"))
        product = graph.product(
            _gelu_new_bf16(graph, gate),
            graph.cast(value, trt.float32),
        )
        update = graph.linear(product, param(f"{ffn}.wo.weight"))
        hidden = _add_residual(graph, hidden, update)

    hidden = graph.rms_norm(hidden, param("encoder.final_layer_norm.weight"), NORM_EPS)
    graph.mark(graph.reshape(hidden, (1, TEXT_LENGTH, TEXT_DIM)), "text_embeddings")
    return graph.serialize("text encoder", 8)


def build_text_encoder(directory, verbose=False):
    with open_shards(directory, "model.safetensors.index.json", text_shapes()) as shards:
        return _build(lambda name: shards[name].get_tensor(name), verbose)
