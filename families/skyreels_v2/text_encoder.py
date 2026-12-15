# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SkyReels V2 UMT5 prompt embeddings."""

import math

import numpy as np
import tensorrt as trt

from .checkpoint import NORM_EPS, TEXT_DIM
from .graph import Graph
from .position import umt5_buckets
from .precision import add_precision_layer
from .profile import TEXT_LENGTH
from .weights import open_shards, text_shapes


def _store_bf16(graph, tensor, name):
    tensor = graph.cast(tensor, trt.bfloat16)
    tensor.name = name
    return tensor


def _gelu_new_bf16(graph, tensor, name="gelu"):
    """UMT5's staged BF16 GELU with a bounded tanh polynomial."""
    x = graph.cast(tensor, trt.float32)

    def rounded(value, suffix):
        return graph.cast(_store_bf16(graph, value, f"{name}.{suffix}"), trt.float32)

    # Outside [-8, 8] the inner tanh already rounds to ±1. Bound the
    # polynomial input before cubing and preserve x for the outer product.
    bounded = graph.binary(x, graph.scalar(-8.0, 2), trt.ElementWiseOperation.MAX)
    bounded = graph.binary(bounded, graph.scalar(8.0, 2), trt.ElementWiseOperation.MIN)
    square = rounded(graph.product(bounded, bounded), "square")
    cube = rounded(graph.product(square, bounded), "cube")
    cubic_term = rounded(graph.product(cube, graph.scalar(0.044715, 2)), "cubic")
    polynomial = rounded(graph.add(bounded, cubic_term), "polynomial")
    argument = rounded(
        graph.product(polynomial, graph.scalar(math.sqrt(2.0 / math.pi), 2)), "argument"
    )
    tanh = rounded(graph.activate(argument, trt.ActivationType.TANH), "tanh")
    shifted = rounded(graph.add(graph.scalar(1.0, 2), tanh), "shift")
    half = rounded(graph.product(x, graph.scalar(0.5, 2)), "half")
    return _store_bf16(graph, graph.product(half, shifted), f"{name}.output")


def _linear(graph, tensor, weight, name):
    matrix = graph.constant(weight, trt.bfloat16)
    output = graph.matmul(graph.cast(tensor, trt.bfloat16), matrix, transpose=True)
    return _store_bf16(graph, output, name)


def _rms_norm(graph, tensor, weight, name):
    values = graph.cast(tensor, trt.float32)
    absolute = graph.net.add_unary(values, trt.UnaryOperation.ABS).get_output(0)
    peak = graph.net.add_reduce(absolute, trt.ReduceOperation.MAX, 1 << 1, True).get_output(0)
    divide = trt.ElementWiseOperation.DIV
    # Normal rows retain the reference reduction order. Rescale only above
    # a safe squaring bound, leaving headroom even for a summed reduction.
    scale = graph.binary(
        graph.binary(peak, graph.scalar(1.0e16, 2), divide),
        graph.scalar(1.0, 2),
        trt.ElementWiseOperation.MAX,
    )
    values = graph.binary(values, scale, divide)
    mean = graph.net.add_reduce(graph.product(values, values), trt.ReduceOperation.AVG, 2, True)
    epsilon = graph.binary(graph.binary(graph.scalar(NORM_EPS, 2), scale, divide), scale, divide)
    variance = graph.add(mean.get_output(0), epsilon)
    root = graph.net.add_unary(variance, trt.UnaryOperation.SQRT).get_output(0)
    inverse = graph.net.add_unary(root, trt.UnaryOperation.RECIP).get_output(0)
    normalized = _store_bf16(graph, graph.product(values, inverse), f"{name}.normalized")
    affine = graph.product(normalized, graph.constant(weight.reshape(1, -1), trt.bfloat16))
    return _store_bf16(graph, affine, name)


def _attention_values(graph, q, k, v, bias, mask, *, name="umt5"):
    def store_bf16(value, boundary):
        value = _store_bf16(graph, value, f"{name}.{boundary}")
        return graph.cast(value, trt.float32)

    # UMT5 projects into heads with the training scale already in its weights.
    # Softmax and the wide-logit fallback run in FP32. Keep the BF16
    # GEMM boundaries in the ordinary path to match the reference.
    scores = graph.matmul(graph.cast(q, trt.float32), graph.cast(k, trt.float32), transpose=True)
    bias = graph.cast(graph.cast(bias, trt.bfloat16), trt.float32)
    full_logits = graph.add(scores, bias)
    typed_scores = _store_bf16(graph, graph.matmul(q, k, transpose=True), f"{name}.scores")
    min_bf16 = graph.constant([[[[-3.3895313892515355e38]]]], trt.bfloat16)
    biased_scores = graph.add(typed_scores, graph.cast(bias, trt.bfloat16))
    masked_scores = graph.net.add_select(mask, biased_scores, min_bf16).get_output(0)
    rounded_logits = store_bf16(masked_scores, "biased_scores")
    # Keep full precision if a valid dot product or adjusted score enters
    # the range where BF16 spacing can erase a one-unit logit difference.
    peaks = graph.binary(
        graph.net.add_unary(scores, trt.UnaryOperation.ABS).get_output(0),
        graph.net.add_unary(full_logits, trt.UnaryOperation.ABS).get_output(0),
        trt.ElementWiseOperation.MAX,
    )
    peaks = graph.net.add_select(mask, peaks, graph.scalar(0.0, 4)).get_output(0)
    peak = graph.net.add_reduce(peaks, trt.ReduceOperation.MAX, 1 << 3, True).get_output(0)
    use_bf16 = graph.binary(peak, graph.scalar(256.0, 4), trt.ElementWiseOperation.LESS)
    masked = graph.net.add_select(mask, full_logits, graph.scalar(-np.finfo(np.float32).max, 4))
    logits = graph.net.add_select(use_bf16, rounded_logits, masked.get_output(0)).get_output(0)
    softmax = graph.net.add_softmax(logits)
    softmax.axes = 1 << 3
    probs = softmax.get_output(0)
    rounded_probs = add_precision_layer(graph, "softmax", [logits], f"{name}.probabilities")
    rounded_context = store_bf16(graph.matmul(rounded_probs, v), "context")
    full_context = graph.matmul(probs, graph.cast(v, trt.float32))
    return graph.net.add_select(use_bf16, rounded_context, full_context).get_output(0)


def _attention(graph, hidden, mask, buckets, param, prefix):
    seq = TEXT_LENGTH
    heads = 64
    dim = 64
    q, k, v = [
        graph.reshape(
            _linear(
                graph, hidden, param(f"{prefix}.{projection}.weight"), f"{prefix}.{projection}"
            ),
            (1, seq, heads, dim),
            after=[0, 2, 1, 3],
        )
        for projection in ("q", "k", "v")
    ]
    bias = graph.constant(param(f"{prefix}.relative_attention_bias.weight"))
    bias = graph.net.add_gather(bias, buckets, 0).get_output(0)
    bias = graph.reshape(bias, (1, seq, seq, heads), after=[0, 3, 1, 2])
    result = _attention_values(graph, q, k, v, bias, mask, name=prefix)
    rows = graph.reshape(result, (seq, TEXT_DIM), before=[0, 2, 1, 3])
    return _linear(graph, rows, param(f"{prefix}.o.weight"), f"{prefix}.o")


def _add_residual(graph, hidden, update, name):
    return _store_bf16(graph, graph.add(hidden, update), name)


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
        normed = _rms_norm(
            graph, hidden, param(f"{prefix}.0.layer_norm.weight"), f"{prefix}.0.norm"
        )
        attn = _attention(graph, normed, mask, buckets, param, f"{prefix}.0.SelfAttention")
        hidden = _add_residual(graph, hidden, attn, f"{prefix}.0.residual")
        normed = _rms_norm(
            graph, hidden, param(f"{prefix}.1.layer_norm.weight"), f"{prefix}.1.norm"
        )
        ffn = f"{prefix}.1.DenseReluDense"
        gate = _linear(graph, normed, param(f"{ffn}.wi_0.weight"), f"{ffn}.wi_0")
        value = _linear(graph, normed, param(f"{ffn}.wi_1.weight"), f"{ffn}.wi_1")
        activated = _gelu_new_bf16(graph, gate, f"{ffn}.gelu")
        product = _store_bf16(graph, graph.product(activated, value), f"{ffn}.product")
        update = _linear(graph, product, param(f"{ffn}.wo.weight"), f"{ffn}.wo")
        hidden = _add_residual(graph, hidden, update, f"{prefix}.1.residual")

    hidden = _rms_norm(graph, hidden, param("encoder.final_layer_norm.weight"), "final_norm")
    graph.mark(graph.reshape(hidden, (1, TEXT_LENGTH, TEXT_DIM)), "text_embeddings")
    return graph.serialize("text encoder", 8)


def build_text_encoder(directory, verbose=False):
    with open_shards(directory, "model.safetensors.index.json", text_shapes()) as shards:
        return _build(lambda name: shards[name].get_tensor(name), verbose)
