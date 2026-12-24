# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GOT-OCR 2.0 patch encoder, 2-D relative attention, and image projection."""

import numpy as np
import tensorrt as trt

from .checkpoint import PROJECTOR, VISION_TOWER
from .config import IMAGE_SIZE, IMAGE_TOKENS, TEXT, VISION
from .graph import Graph, create_network, serialize


def _conv(graph, value, name, stride=1, padding=0):
    weights = graph.weights[name + ".weight"]
    bias = graph.weights.get(name + ".bias")
    if graph.np_dtype != np.float32:
        weights = np.ascontiguousarray(weights, dtype=graph.np_dtype)
        bias = None if bias is None else np.ascontiguousarray(bias, dtype=graph.np_dtype)
        graph.buffers.extend(value for value in (weights, bias) if value is not None)
    layer = graph.net.add_convolution_nd(
        graph.cast(value, graph.dtype), weights.shape[0], weights.shape[2:], trt.Weights(weights),
        trt.Weights() if bias is None else trt.Weights(bias),
    )
    layer.stride_nd = (stride, stride)
    layer.padding_nd = (padding, padding)
    return layer.get_output(0)


def _norm(graph, value, name, epsilon=VISION["layer_norm_eps"]):
    value = graph.cast(value, trt.float32)
    axis = 1 << (len(value.shape) - 1)
    mean = graph.net.add_reduce(value, trt.ReduceOperation.AVG, axis, True).get_output(0)
    centered = graph.op(value, mean, trt.ElementWiseOperation.SUB)
    square = graph.op(centered, centered, trt.ElementWiseOperation.PROD)
    variance = graph.net.add_reduce(square, trt.ReduceOperation.AVG, axis, True).get_output(0)
    eps = graph.const(np.full((1,) * len(value.shape), epsilon, np.float32))
    deviation = graph.net.add_unary(graph.add(variance, eps), trt.UnaryOperation.SQRT).get_output(0)
    normalized = graph.op(centered, deviation, trt.ElementWiseOperation.DIV)
    shape = (1,) * (len(value.shape) - 1) + (-1,)
    scaled = graph.op(normalized, graph.reshape(graph.weight(name + ".weight"), shape),
                      trt.ElementWiseOperation.PROD)
    return graph.add(scaled, graph.reshape(graph.weight(name + ".bias"), shape))


def _relative_scores(graph, query, name, batch, size):
    indices = np.arange(size)[:, None] - np.arange(size)[None, :] + size - 1
    height = graph.const(graph.weights[name + ".rel_pos_h"][indices])
    width = graph.const(graph.weights[name + ".rel_pos_w"][indices])
    query = graph.reshape(graph.cast(query, trt.float32), (batch, size, size, query.shape[-1]))
    scores_h = graph.net.add_einsum([query, height], "bhwc,hkc->bhwk").get_output(0)
    scores_w = graph.net.add_einsum([query, width], "bhwc,wkc->bhwk").get_output(0)
    return (graph.reshape(scores_h, (batch, size, size, size, 1)),
            graph.reshape(scores_w, (batch, size, size, 1, size)))


def _attention(graph, value, name):
    n, size, _, channels = value.shape
    heads = VISION["num_attention_heads"]
    head_size = channels // heads
    area = size * size
    qkv = graph.linear(graph.reshape(value, (n * area, channels)), name + ".qkv", bias=True, dtype=graph.dtype)
    qkv = graph.reshape(qkv, (n, area, 3, heads, head_size))
    qkv = graph.transpose(qkv, (2, 0, 3, 1, 4))
    qkv = graph.reshape(qkv, (3, n * heads, area, head_size))
    query, key, values = [graph.gather(qkv, index) for index in range(3)]
    scores_h, scores_w = _relative_scores(graph, query, name, n * heads, size)
    offsets = graph.reshape(graph.add(scores_h, scores_w), (n * heads, area, area))
    attended = graph.attention(query, key, values, head_size ** -0.5, bias=offsets)
    attended = graph.reshape(attended, (n, heads, area, head_size))
    attended = graph.transpose(attended, (0, 2, 1, 3))
    projected = graph.linear(graph.reshape(attended, (n * area, channels)), name + ".proj", bias=True)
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
    return graph.net.add_slice(merged, (0, 0, 0, 0), (1, grid, grid, hidden), (1, 1, 1, 1)).get_output(0)


def _block(graph, value, index, epsilon):
    name = f"{VISION_TOWER}layers.{index}"
    normalized = _norm(graph, value, name + ".layer_norm1", epsilon)
    attend = _attention if index in VISION["global_attn_indexes"] else _window_attention
    residual = graph.add(value, attend(graph, normalized, name + ".attn"))
    normalized = _norm(graph, residual, name + ".layer_norm2", epsilon)
    hidden = graph.gelu(graph.linear(normalized, name + ".mlp.lin1", bias=True, dtype=graph.dtype))
    return graph.add(residual, graph.linear(hidden, name + ".mlp.lin2", bias=True))


def _neck(graph, value):
    value = graph.transpose(value, (0, 3, 1, 2))
    for index in (1, 2):
        value = _conv(graph, value, f"{VISION_TOWER}neck.conv{index}", padding=index - 1)
        value = _norm(graph, graph.transpose(value, (0, 2, 3, 1)), f"{VISION_TOWER}neck.layer_norm{index}")
        value = graph.transpose(value, (0, 3, 1, 2))
    return value


def build_vision_engine(weights, *, epsilon, precision="fp32", verbose=False):
    """Build the complete single-page image feature extractor."""
    logger, builder, network, settings = create_network(verbose)
    graph = Graph(network, weights, precision)
    pixels = network.add_input("pixel_values", trt.float32, (1, 3, IMAGE_SIZE, IMAGE_SIZE))
    value = _conv(graph, pixels, VISION_TOWER + "patch_embed.projection", stride=VISION["patch_size"])
    value = graph.add(graph.cast(graph.transpose(value, (0, 2, 3, 1)), trt.float32),
                      graph.weight(VISION_TOWER + "pos_embed"))
    for index in range(VISION["num_hidden_layers"]):
        value = _block(graph, value, index, epsilon)
    value = _neck(graph, value)
    for index in (1, 2):
        value = _conv(graph, value, f"{PROJECTOR}conv_upsampler{index}", stride=2, padding=1)
    hidden = TEXT["hidden_size"]
    rows = graph.transpose(graph.reshape(value, (hidden, IMAGE_TOKENS)), (1, 0))
    graph.mark(graph.linear(rows, PROJECTOR + "multimodal_projector", bias=True), "image_features")
    return serialize(builder, network, settings, None, graph.buffers)
