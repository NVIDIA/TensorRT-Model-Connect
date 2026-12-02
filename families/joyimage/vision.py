# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fixed-image Qwen3-VL vision tower and DeepStack merger heads."""

import math
from dataclasses import dataclass
from pathlib import Path

import ml_dtypes
import numpy as np
import tensorrt as trt

from . import text, trt_ops as ops
from .weights import positive_int, read_json, read_safetensors, take


@dataclass(frozen=True)
class VisionConfig:
    patch: int
    merge: int
    temporal_patch: int
    hidden: int
    output: int
    intermediate: int
    heads: int
    layers: int
    positions: int
    deepstack: tuple[int, ...]


def load_config(directory: Path) -> VisionConfig:
    raw = read_json(directory / "config.json")["vision_config"]
    if raw["hidden_act"] != "gelu_pytorch_tanh" or raw["in_channels"] != 3:
        raise ValueError("unsupported Qwen3-VL vision input or activation")
    names = (
        "patch_size",
        "spatial_merge_size",
        "temporal_patch_size",
        "hidden_size",
        "out_hidden_size",
        "intermediate_size",
        "num_heads",
        "depth",
        "num_position_embeddings",
    )
    deepstack = tuple(raw["deepstack_visual_indexes"])
    if any(type(index) is not int for index in deepstack):
        raise ValueError("Qwen3-VL DeepStack indices must be integers")
    config = VisionConfig(
        *(positive_int(raw[name], name) for name in names),
        deepstack,
    )
    if (
        (config.patch, config.merge, config.temporal_patch) != (16, 2, 2)
        or config.heads <= 0
        or config.hidden % (config.heads * 4)
        or config.positions <= 0
        or math.isqrt(config.positions) ** 2 != config.positions
        or tuple(sorted(set(config.deepstack))) != config.deepstack
        or any(index < 0 or index >= config.layers for index in config.deepstack)
    ):
        raise ValueError("unsupported Qwen3-VL vision layout")
    return config


def _linear(graph, x, weights, name, width):
    return ops.linear(
        graph,
        x,
        take(weights, name + ".weight", (width, int(x.shape[-1]))),
        take(weights, name + ".bias", (width,)),
    )


def _norm(graph, x, weights, name):
    width = int(x.shape[-1])
    return ops.layer_norm(
        graph,
        x,
        1e-6,
        take(weights, name + ".weight", (width,)),
        take(weights, name + ".bias", (width,)),
    )


def _half_angles(rows, cols, head_dim):
    dim = head_dim // 2
    frequencies = np.float32(1) / 10000 ** (np.arange(0, dim, 2, dtype=np.float32) / dim)
    return np.concatenate((rows[:, None] * frequencies, cols[:, None] * frequencies), axis=1)


def _rotary(graph, x, cos, sin):
    fp32 = ops.cast(graph, x, ops.FP32)
    return ops.cast(graph, text.rotate_half(graph, fp32, cos, sin), graph.compute)


def _interpolate(table, grid_h, grid_w, rows, cols):
    # The source computes the four products and three sums in the checkpoint dtype.
    side = math.isqrt(table.shape[0])
    yy = np.linspace(0, side - 1, grid_h, dtype=np.float32)[rows]
    xx = np.linspace(0, side - 1, grid_w, dtype=np.float32)[cols]
    lo_y, lo_x = yy.astype(np.int32), xx.astype(np.int32)
    hi_y, hi_x = np.minimum(lo_y + 1, side - 1), np.minimum(lo_x + 1, side - 1)
    dy, dx = (yy - lo_y).astype(np.float32), (xx - lo_x).astype(np.float32)
    parts = (
        (lo_y, lo_x, (1 - dy) * (1 - dx)),
        (lo_y, hi_x, (1 - dy) * dx),
        (hi_y, lo_x, dy * (1 - dx)),
        (hi_y, hi_x, dy * dx),
    )
    products = [table[y * side + x] * w[:, None].astype(table.dtype) for y, x, w in parts]
    return products[0] + products[1] + products[2] + products[3]


def _block(graph, x, config, weights, key, cos, sin):
    sequence = int(x.shape[0])
    dim = config.hidden // config.heads
    normed = _norm(graph, x, weights, key + ".norm1")
    qkv = _linear(graph, normed, weights, key + ".attn.qkv", config.hidden * 3)
    q, k, v = (
        ops.reshape(
            graph,
            ops.slice_axis(graph, qkv, 1, i * config.hidden, config.hidden),
            (sequence, config.heads, dim),
        )
        for i in range(3)
    )
    context = ops.attention(
        graph,
        text.to_heads(graph, _rotary(graph, q, cos, sin)),
        text.to_heads(graph, _rotary(graph, k, cos, sin)),
        text.to_heads(graph, v),
    )
    context = ops.reshape(
        graph, ops.transpose(graph, context, (0, 2, 1, 3)), (sequence, config.hidden)
    )
    x = ops.add(graph, x, _linear(graph, context, weights, key + ".attn.proj", config.hidden))
    mlp = _linear(
        graph,
        _norm(graph, x, weights, key + ".norm2"),
        weights,
        key + ".mlp.linear_fc1",
        config.intermediate,
    )
    mlp = _linear(graph, ops.gelu_tanh(graph, mlp), weights, key + ".mlp.linear_fc2", config.hidden)
    return ops.add(graph, x, mlp)


def _merger(graph, x, config, weights, name, *, postshuffle):
    width = config.hidden * config.merge**2
    shape = (int(x.shape[0]) // config.merge**2, width)
    if not postshuffle:
        x = _norm(graph, x, weights, name + ".norm")
    x = ops.reshape(graph, x, shape)
    if postshuffle:
        x = _norm(graph, x, weights, name + ".norm")
    x = _linear(graph, x, weights, name + ".linear_fc1", width)
    values = ops.cast(graph, x, ops.FP32)
    argument = ops.mul_scalar(graph, values, math.sqrt(0.5))
    erf = graph.network.add_unary(argument, trt.UnaryOperation.ERF).get_output(0)
    gelu = ops.mul(graph, ops.mul_scalar(graph, values, 0.5), ops.add_scalar(graph, erf, 1.0))
    return _linear(graph, gelu, weights, name + ".linear_fc2", config.output)


def build_layers(graph, image, directory, config):
    """Return one merged embedding plus the three early decoder injections."""
    _, channels, height, width = ops.shape_of(image)
    ph, pw = height // config.patch, width // config.patch
    patch, merge = config.patch, config.merge
    gh, gw = ph // merge, pw // merge
    # The RGB image is duplicated on the temporal axis by the HF processor.
    # Keep both temporal taps and the original order at the BF16 GEMM boundary.
    tiled = ops.reshape(graph, image, (channels, gh, merge, patch, gw, merge, patch))
    tiled = ops.transpose(graph, tiled, (1, 4, 2, 5, 0, 3, 6))
    tiled = ops.reshape(graph, tiled, (ph * pw, channels, 1, patch, patch))
    tiled = ops.reshape(
        graph,
        ops.concat(graph, [tiled, tiled], 2),
        (ph * pw, channels * config.temporal_patch * patch * patch),
    )
    prefix = "model.visual."
    source_weights = read_safetensors(directory, (prefix,))
    weights = {name.removeprefix(prefix): val for name, val in source_weights.items()}
    patch_weight = take(
        weights,
        "patch_embed.proj.weight",
        (config.hidden, channels, config.temporal_patch, patch, patch),
    )
    x = ops.linear(
        graph,
        tiled,
        patch_weight.reshape(config.hidden, -1),
        take(weights, "patch_embed.proj.bias", (config.hidden,)),
    )
    row, col = np.indices((ph, pw)).reshape(2, gh, merge, gw, merge)
    rows = row.transpose(0, 2, 1, 3).ravel()
    cols = col.transpose(0, 2, 1, 3).ravel()
    position = take(weights, "pos_embed.weight", (config.positions, config.hidden))
    position = _interpolate(position.astype(ml_dtypes.bfloat16), ph, pw, rows, cols)
    x = ops.add(graph, x, ops.constant_compute(graph, position))
    angles = _half_angles(
        rows.astype(np.float32), cols.astype(np.float32), config.hidden // config.heads
    )
    cos, sin = (ops.constant(graph, fn(angles)[:, None, :]) for fn in (np.cos, np.sin))

    deepstack = []
    for index in range(config.layers):
        x = _block(graph, x, config, weights, f"blocks.{index}", cos, sin)
        if index in config.deepstack:
            merger_name = f"deepstack_merger_list.{len(deepstack)}"
            deepstack.append(_merger(graph, x, config, weights, merger_name, postshuffle=True))
    return _merger(graph, x, config, weights, "merger", postshuffle=False), deepstack
