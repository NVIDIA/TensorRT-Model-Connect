# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SigLIP and SAM patch encoders with the DeepSeek-VL Hybrid aligner."""

import numpy as np
import tensorrt as trt

from .checkpoint import (
    ALIGNER,
    EARLY_NECK,
    IMAGE_TOKENS,
    SAM,
    SAM_ALPHA,
    SAM_GLOBAL_LAYERS,
    SAM_PROJECTION,
    SAM_SIZE,
    SIGLIP,
    SIGLIP_SIZE,
)
from .graph import Graph, create_network, serialize


def _conv(graph, value, name, stride=1, padding=0):
    weights = np.ascontiguousarray(graph.weights[name + ".weight"], dtype=np.float32)
    source_bias = graph.weights.get(name + ".bias")
    bias = None if source_bias is None else np.ascontiguousarray(source_bias, dtype=np.float32)
    graph.buffers.append(weights)
    if bias is not None:
        graph.buffers.append(bias)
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
    axis = 1 << (len(value.shape) - 1)
    mean = graph.net.add_reduce(value, trt.ReduceOperation.AVG, axis, True).get_output(0)
    centered = graph.op(value, mean, trt.ElementWiseOperation.SUB)
    square = graph.op(centered, centered, trt.ElementWiseOperation.PROD)
    variance = graph.net.add_reduce(square, trt.ReduceOperation.AVG, axis, True).get_output(0)
    eps = graph.const(np.full((1,) * len(value.shape), 1e-6, np.float32))
    deviation = graph.net.add_unary(graph.add(variance, eps), trt.UnaryOperation.SQRT).get_output(0)
    normalized = graph.op(centered, deviation, trt.ElementWiseOperation.DIV)
    shape = (1,) * (len(value.shape) - 1) + (-1,)
    scaled = graph.op(
        normalized,
        graph.reshape(graph.weight(name + ".weight"), shape),
        trt.ElementWiseOperation.PROD,
    )
    return graph.add(scaled, graph.reshape(graph.weight(name + ".bias"), shape))


def _relative_scores(graph, query, name, batch, size):
    indices = np.arange(size)[:, None] - np.arange(size)[None, :] + size - 1
    height = graph.const(graph.weights[name + ".rel_pos_h"][indices].astype(np.float32))
    width = graph.const(graph.weights[name + ".rel_pos_w"][indices].astype(np.float32))
    query = graph.reshape(query, (batch, size, size, query.shape[-1]))
    scores_h = graph.net.add_einsum([query, height], "bhwc,hkc->bhwk").get_output(0)
    scores_w = graph.net.add_einsum([query, width], "bhwc,wkc->bhwk").get_output(0)
    return (
        graph.reshape(scores_h, (batch, size, size, size, 1)),
        graph.reshape(scores_w, (batch, size, size, 1, size)),
    )


def _attention(graph, value, name):
    n, size, _, channels = value.shape
    heads = 12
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
    window = 14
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
    name = f"{SAM}layers.{index}"
    normalized = _norm(graph, value, name + ".layer_norm1")
    attend = _attention if index in SAM_GLOBAL_LAYERS else _window_attention
    residual = graph.add(value, attend(graph, normalized, name + ".attn"))
    normalized = _norm(graph, residual, name + ".layer_norm2")
    hidden = graph.gelu(graph.linear(normalized, name + ".mlp.lin1", bias=True))
    return graph.add(residual, graph.linear(hidden, name + ".mlp.lin2", bias=True))


def _neck(graph, value, prefix):
    value = graph.transpose(value, (0, 3, 1, 2))
    for index in (1, 2):
        value = _conv(graph, value, f"{prefix}conv{index}", padding=index - 1)
        value = _norm(graph, graph.transpose(value, (0, 2, 3, 1)), f"{prefix}layer_norm{index}")
        value = graph.transpose(value, (0, 3, 1, 2))
    return value


def _sam_projection(graph, value):
    resize = graph.net.add_resize(value)
    resize.resize_mode = trt.InterpolationMode.LINEAR
    resize.coordinate_transformation = trt.ResizeCoordinateTransformation.HALF_PIXEL
    resize.shape = (1, 256, 96, 96)
    value = resize.get_output(0)
    for index in (1, 2):
        value = _conv(graph, value, f"{SAM_PROJECTION}conv{index}", stride=2, padding=1)
    return value


def _sam(graph, pixels):
    value = _conv(graph, pixels, SAM + "patch_embed.projection", stride=16)
    value = graph.add(graph.transpose(value, (0, 2, 3, 1)), graph.weight(SAM + "pos_embed"))
    for index in range(SAM_GLOBAL_LAYERS[0] + 1):
        value = _block(graph, value, index)
    early = value
    for index in range(SAM_GLOBAL_LAYERS[0] + 1, 12):
        value = _block(graph, value, index)
    early = _sam_projection(graph, _neck(graph, early, EARLY_NECK))
    final = _sam_projection(graph, _neck(graph, value, SAM + "neck."))
    alpha = graph.reshape(graph.weight(SAM_ALPHA), (1, 1, 1, 1))
    merged = graph.add(final, graph.op(early, alpha, trt.ElementWiseOperation.PROD))
    return graph.transpose(graph.reshape(merged, (1024, IMAGE_TOKENS)), (1, 0))


def _siglip_attention(graph, value, prefix):
    projections = [
        graph.linear(value, f"{prefix}.{name}_proj", bias=True) for name in ("q", "k", "v")
    ]
    query, key, values = [
        graph.transpose(graph.reshape(projected, (IMAGE_TOKENS, 16, 64)), (1, 0, 2))
        for projected in projections
    ]
    attended = graph.attention(query, key, values, 64**-0.5)
    rows = graph.reshape(graph.transpose(attended, (1, 0, 2)), (IMAGE_TOKENS, 1024))
    return graph.linear(rows, prefix + ".out_proj", bias=True)


def _siglip(graph, pixels):
    value = _conv(graph, pixels, SIGLIP + "embeddings.patch_embedding", stride=16)
    patches = graph.transpose(graph.reshape(value, (1024, IMAGE_TOKENS)), (1, 0))
    value = graph.add(patches, graph.weight(SIGLIP + "embeddings.position_embedding.weight"))
    for index in range(24):
        prefix = f"{SIGLIP}encoder.layers.{index}"
        normalized = _norm(graph, value, prefix + ".layer_norm1")
        value = graph.add(value, _siglip_attention(graph, normalized, prefix + ".self_attn"))
        normalized = _norm(graph, value, prefix + ".layer_norm2")
        inner = graph.gelu(graph.linear(normalized, prefix + ".mlp.fc1", bias=True))
        value = graph.add(value, graph.linear(inner, prefix + ".mlp.fc2", bias=True))
    return _norm(graph, value, SIGLIP + "post_layernorm")


def build_vision_engine(weights, *, verbose=False):
    """Encode two resolutions of the same image and align rows to the Llama input."""
    logger, builder, network, settings = create_network(verbose)
    graph = Graph(network, weights)
    low = network.add_input("pixel_values", trt.float32, (1, 3, SIGLIP_SIZE, SIGLIP_SIZE))
    high = network.add_input("high_res_pixel_values", trt.float32, (1, 3, SAM_SIZE, SAM_SIZE))
    high_features = graph.linear(_sam(graph, high), ALIGNER + "high_res_vision_proj", bias=True)
    low_features = graph.linear(_siglip(graph, low), ALIGNER + "vision_proj", bias=True)
    join = network.add_concatenation([high_features, low_features])
    join.axis = 1
    aligned = graph.linear(graph.gelu(join.get_output(0)), ALIGNER + "proj", bias=True)
    graph.mark(aligned, "image_features")
    return serialize(builder, network, settings, None, graph.buffers)
