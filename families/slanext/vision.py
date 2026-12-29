# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Patch encoder with windowed and global 2-D relative attention."""

import numpy as np
import tensorrt as trt

from .config import ATTENTION_CELL, FEATURE_COUNT, HIDDEN_SIZE, IMAGE_SIZE, VISION, VISION_TOWER
from .graph import build_engine


def _conv(graph, value, name, stride=1, padding=0):
    weights = np.ascontiguousarray(graph.weights[name + ".weight"], dtype=graph.dtype)
    bias = graph.weights.get(name + ".bias")
    if bias is not None:
        bias = np.ascontiguousarray(bias, dtype=graph.dtype)
    graph.buffers += [weights, bias]
    layer = graph.net.add_convolution_nd(
        value,
        weights.shape[0],
        weights.shape[2:],
        trt.Weights(weights),
        trt.Weights() if bias is None else trt.Weights(bias),
    )
    layer.stride_nd = (stride, stride)
    layer.padding_nd = (padding, padding)
    return layer.get_output(0)


def _norm(graph, value, name):
    # Center before squaring, and keep both reductions in FP32: in fp16 engines the
    # normalization is an FP32 island (residual values squared can exceed the fp16 range).
    work = value.dtype
    value = graph.cast(value, trt.float32)
    axis = 1 << (len(value.shape) - 1)
    mean = graph.net.add_reduce(value, trt.ReduceOperation.AVG, axis, True).get_output(0)
    centered = graph.op(value, mean, trt.ElementWiseOperation.SUB)
    square = graph.op(centered, centered, trt.ElementWiseOperation.PROD)
    variance = graph.net.add_reduce(square, trt.ReduceOperation.AVG, axis, True).get_output(0)
    eps = graph.const(np.full((1,) * len(value.shape), VISION["layer_norm_eps"], np.float32))
    deviation = graph.net.add_unary(graph.add(variance, eps), trt.UnaryOperation.SQRT).get_output(0)
    normalized = graph.op(centered, deviation, trt.ElementWiseOperation.DIV)
    normalized = graph.cast(normalized, work)
    shape = (1,) * (len(value.shape) - 1) + (-1,)
    scaled = graph.op(
        normalized,
        graph.reshape(graph.weight(name + ".weight"), shape),
        trt.ElementWiseOperation.PROD,
    )
    return graph.add(scaled, graph.reshape(graph.weight(name + ".bias"), shape))


def _relative_scores(graph, query, name, batch, size):
    indices = np.arange(size)[:, None] - np.arange(size)[None, :] + size - 1
    height = graph.const(graph.weights[name + ".rel_pos_h"][indices].astype(graph.dtype))
    width = graph.const(graph.weights[name + ".rel_pos_w"][indices].astype(graph.dtype))
    query = graph.reshape(query, (batch, size, size, query.shape[-1]))
    scores_h = graph.net.add_einsum([query, height], "bhwc,hkc->bhwk").get_output(0)
    scores_w = graph.net.add_einsum([query, width], "bhwc,wkc->bhwk").get_output(0)
    return (
        graph.reshape(scores_h, (batch, size, size, size, 1)),
        graph.reshape(scores_w, (batch, size, size, 1, size)),
    )


def _attention(graph, value, name):
    n, size, _, channels = value.shape
    heads = VISION["num_attention_heads"]
    head_size = channels // heads
    area = size * size
    qkv = graph.linear(graph.reshape(value, (n * area, channels)), name + ".qkv", bias=True)
    qkv = graph.reshape(qkv, (n, area, 3, heads, head_size))
    qkv = graph.transpose(qkv, (2, 0, 3, 1, 4))
    qkv = graph.reshape(qkv, (3, n * heads, area, head_size))
    query, key, values = [graph.gather(qkv, index) for index in range(3)]
    scores = graph.matmul(graph.scalar(query, head_size**-0.5), key, transpose_right=True)
    scores_h, scores_w = _relative_scores(graph, query, name, n * heads, size)
    offsets = graph.reshape(graph.add(scores_h, scores_w), (n * heads, area, area))
    softmax = graph.net.add_softmax(graph.add(scores, offsets))
    softmax.axes = 1 << 2
    attended = graph.matmul(softmax.get_output(0), values)
    attended = graph.reshape(attended, (n, heads, area, head_size))
    attended = graph.transpose(attended, (0, 2, 1, 3))
    projected = graph.linear(
        graph.reshape(attended, (n * area, channels)), name + ".proj", bias=True
    )
    return graph.reshape(projected, (n, size, size, channels))


def _window_attention(graph, value, name):
    _, grid, _, hidden = value.shape
    window = VISION["window_size"]
    count = (grid + window - 1) // window
    padded = count * window
    copied = graph.net.add_slice(value, (0, 0, 0, 0), (1, padded, padded, hidden), (1, 1, 1, 1))
    copied.mode = trt.SampleMode.FILL
    windows = graph.reshape(copied.get_output(0), (count, window, count, window, hidden))
    windows = graph.transpose(windows, (0, 2, 1, 3, 4))
    windows = graph.reshape(windows, (count * count, window, window, hidden))
    attended = _attention(graph, windows, name)
    attended = graph.reshape(attended, (count, count, window, window, hidden))
    attended = graph.transpose(attended, (0, 2, 1, 3, 4))
    merged = graph.reshape(attended, (1, padded, padded, hidden))
    return graph.net.add_slice(
        merged, (0, 0, 0, 0), (1, grid, grid, hidden), (1, 1, 1, 1)
    ).get_output(0)


def _block(graph, value, index):
    name = f"{VISION_TOWER}layers.{index}"
    normalized = _norm(graph, value, name + ".layer_norm1")
    attend = _attention if index in VISION["global_attn_indexes"] else _window_attention
    residual = graph.add(value, attend(graph, normalized, name + ".attn"))
    normalized = _norm(graph, residual, name + ".layer_norm2")
    hidden = graph.gelu(graph.linear(normalized, name + ".mlp.lin1", bias=True))
    return graph.add(residual, graph.linear(hidden, name + ".mlp.lin2", bias=True))


def _neck(graph, value):
    value = graph.transpose(value, (0, 3, 1, 2))
    for index in (1, 2):
        value = _conv(graph, value, f"{VISION_TOWER}neck.conv{index}", padding=index - 1)
        value = _norm(
            graph, graph.transpose(value, (0, 2, 3, 1)), f"{VISION_TOWER}neck.layer_norm{index}"
        )
        value = graph.transpose(value, (0, 3, 1, 2))
    return value


def _define_encoder(graph):
    pixels = graph.net.add_input("pixel_values", trt.float32, (1, 3, IMAGE_SIZE, IMAGE_SIZE))
    pixels = graph.cast(pixels, graph.trt_dtype)
    value = _conv(
        graph, pixels, VISION_TOWER + "patch_embed.projection", stride=VISION["patch_size"]
    )
    value = graph.add(
        graph.transpose(value, (0, 2, 3, 1)), graph.weight(VISION_TOWER + "pos_embed")
    )
    for index in range(VISION["num_hidden_layers"]):
        value = _block(graph, value, index)
    value = _neck(graph, value)
    value = _conv(graph, value, "backbone.post_conv", stride=2, padding=1)
    features = graph.transpose(graph.reshape(value, (HIDDEN_SIZE, FEATURE_COUNT)), (1, 0))
    attention = graph.linear(features, ATTENTION_CELL + ".input_to_hidden")
    # The decoder engine stays FP32: both outputs are FP32 in every encoder precision.
    graph.mark(graph.cast(features, trt.float32), "image_features")
    graph.mark(graph.cast(attention, trt.float32), "attention_features")


def build_encoder(weights, *, precision="fp16", quant=None, verbose):
    dtype = {"fp16": np.float16, "fp32": np.float32}[precision]
    return build_engine(weights, _define_encoder, dtype=dtype, quant=quant, verbose=verbose)
