# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Swin-T feature maps before patch merging, with stage-local normalization."""

from __future__ import annotations

import math

import numpy as np

from . import graph as g
from .config import DEPTHS, NORM_EPS, PATCH_SIZE, SWIN_HEADS, WINDOW_SIZE, MaskFormerConfig

_PREFIX = "model.pixel_level_module.encoder.model"
_STAGE_NORMS = "model.pixel_level_module.encoder.hidden_states_norms"
# The region mask Swin adds to attention scores across shifted-window seams.
_SEAM_MASK = -100.0


def relative_position_index(window: int) -> np.ndarray:
    """`SwinSelfAttention.create_relative_position_index` for a square window."""

    coords = np.stack(np.meshgrid(np.arange(window), np.arange(window), indexing="ij"))
    flat = coords.reshape(2, -1)
    relative = (flat[:, :, None] - flat[:, None, :]).transpose(1, 2, 0) + (window - 1)
    return relative[:, :, 0] * (2 * window - 1) + relative[:, :, 1]


def shifted_window_mask(height: int, width: int, window: int, shift: int) -> np.ndarray:
    """`SwinLayer.get_attn_mask`: (windows, window*window, window*window) of 0 and -100."""

    image = np.zeros((height, width), dtype=np.float32)
    count = 0
    for rows in (slice(0, -window), slice(-window, -shift), slice(-shift, None)):
        for columns in (slice(0, -window), slice(-window, -shift), slice(-shift, None)):
            image[rows, columns] = count
            count += 1
    windows = (
        image.reshape(height // window, window, width // window, window)
        .transpose(0, 2, 1, 3)
        .reshape(-1, window * window)
    )
    difference = windows[:, None, :] - windows[:, :, None]
    return np.where(difference != 0, np.float32(_SEAM_MASK), np.float32(0.0)).astype(np.float32)


def _relative_bias(weights, prefix: str, window: int, heads: int) -> np.ndarray:
    table = np.asarray(weights[f"{prefix}.relative_position_bias_table"], dtype=np.float32)
    index = np.asarray(weights[f"{prefix}.relative_position_index"])
    expected = relative_position_index(window)
    if index.shape != expected.shape or not np.array_equal(index, expected):
        raise ValueError(
            f"maskformer {prefix} relative_position_index does not match a {window}x{window} window"
        )
    if table.shape != ((2 * window - 1) ** 2, heads):
        raise ValueError(
            f"maskformer {prefix} relative_position_bias_table has shape {table.shape}"
        )
    tokens = window * window
    return table[index.reshape(-1)].reshape(tokens, tokens, heads).transpose(2, 0, 1)[None]


def _window_attention(network, hidden, weights, prefix, *, heads, window, mask):
    """Attention inside each window: hidden is (windows, window*window, C)."""

    windows, tokens, channels = g.shape(hidden)
    head_dim = channels // heads
    query = g.split_heads(
        network,
        g.linear(
            network, hidden, weights[f"{prefix}.query.weight"], weights[f"{prefix}.query.bias"]
        ),
        heads,
    )
    key = g.split_heads(
        network,
        g.linear(network, hidden, weights[f"{prefix}.key.weight"], weights[f"{prefix}.key.bias"]),
        heads,
    )
    value = g.split_heads(
        network,
        g.linear(
            network, hidden, weights[f"{prefix}.value.weight"], weights[f"{prefix}.value.bias"]
        ),
        heads,
    )
    scores = g.matmul(network, query, key, transpose_right=True)
    scores = g.div(network, scores, g.scalar_like(network, math.sqrt(head_dim), scores))
    scores = g.add(
        network,
        scores,
        g.constant_like(network, _relative_bias(weights, prefix, window, heads), scores),
    )
    if mask is not None:
        scores = g.add(network, scores, g.constant_like(network, mask[:, None], scores))
    context = g.matmul(network, g.softmax(network, scores, 3), value)
    return g.merge_heads(network, context)


def _block(network, hidden, weights, prefix, *, resolution, heads, shift):
    height, width = resolution
    _, _, channels = g.shape(hidden)
    window = WINDOW_SIZE
    eps = NORM_EPS
    shortcut = hidden
    hidden = g.layer_norm(
        network,
        hidden,
        weights[f"{prefix}.layernorm_before.weight"],
        weights[f"{prefix}.layernorm_before.bias"],
        eps,
    )
    hidden = g.reshape(network, hidden, (1, height, width, channels))
    height_pad = math.ceil(height / window) * window
    width_pad = math.ceil(width / window) * window
    hidden = g.pad_spatial_nhwc(network, hidden, height_pad - height, width_pad - width)
    if shift:
        hidden = g.roll(network, hidden, (-shift, -shift), (1, 2))
    rows, columns = height_pad // window, width_pad // window
    windows = g.shuffle(
        network,
        hidden,
        reshape=(rows, window, columns, window, channels),
        transpose=(0, 2, 1, 3, 4),
    )
    windows = g.reshape(network, windows, (rows * columns, window * window, channels))
    mask = shifted_window_mask(height_pad, width_pad, window, shift) if shift else None
    attended = _window_attention(
        network, windows, weights, f"{prefix}.attention.self", heads=heads, window=window, mask=mask
    )
    attended = g.linear(
        network,
        attended,
        weights[f"{prefix}.attention.output.dense.weight"],
        weights[f"{prefix}.attention.output.dense.bias"],
    )
    attended = g.shuffle(
        network,
        attended,
        reshape=(rows, columns, window, window, channels),
        transpose=(0, 2, 1, 3, 4),
    )
    attended = g.reshape(network, attended, (1, height_pad, width_pad, channels))
    if shift:
        attended = g.roll(network, attended, (shift, shift), (1, 2))
    if (height_pad, width_pad) != (height, width):
        attended = g.slice_static(network, attended, (0, 0, 0, 0), (1, height, width, channels))
    hidden = g.add(network, shortcut, g.reshape(network, attended, (1, height * width, channels)))

    inner = g.layer_norm(
        network,
        hidden,
        weights[f"{prefix}.layernorm_after.weight"],
        weights[f"{prefix}.layernorm_after.bias"],
        eps,
    )
    inner = g.gelu(
        network,
        g.linear(
            network,
            inner,
            weights[f"{prefix}.intermediate.dense.weight"],
            weights[f"{prefix}.intermediate.dense.bias"],
        ),
    )
    inner = g.linear(
        network,
        inner,
        weights[f"{prefix}.output.dense.weight"],
        weights[f"{prefix}.output.dense.bias"],
    )
    return g.add(network, hidden, inner)


def _patch_merging(network, hidden, weights, prefix, *, resolution):
    height, width = resolution
    _, _, channels = g.shape(hidden)
    grid = g.reshape(network, hidden, (1, height, width, channels))
    half = (1, height // 2, width // 2, channels)
    # x[0::2, 0::2], x[1::2, 0::2], x[0::2, 1::2], x[1::2, 1::2] along (rows, columns), in this order.
    pieces = [
        g.slice_static(network, grid, (0, row, column, 0), half, (1, 2, 2, 1))
        for row, column in ((0, 0), (1, 0), (0, 1), (1, 1))
    ]
    merged = g.reshape(
        network, g.concat(network, pieces, 3), (1, (height // 2) * (width // 2), 4 * channels)
    )
    merged = g.layer_norm(
        network, merged, weights[f"{prefix}.norm.weight"], weights[f"{prefix}.norm.bias"], NORM_EPS
    )
    return g.linear(network, merged, weights[f"{prefix}.reduction.weight"])


def build_backbone(network, pixels, weights, config: MaskFormerConfig):
    """Return the four normalized stage feature maps, each (1, C, H, W)."""

    hidden = g.conv2d(
        network,
        pixels,
        weights[f"{_PREFIX}.embeddings.patch_embeddings.projection.weight"],
        weights[f"{_PREFIX}.embeddings.patch_embeddings.projection.bias"],
        stride=PATCH_SIZE,
    )
    hidden = g.tokens_from_nchw(network, hidden)
    hidden = g.layer_norm(
        network,
        hidden,
        weights[f"{_PREFIX}.embeddings.norm.weight"],
        weights[f"{_PREFIX}.embeddings.norm.bias"],
        NORM_EPS,
    )

    features = []
    for stage, (depth, heads) in enumerate(zip(DEPTHS, SWIN_HEADS, strict=True)):
        resolution = config.stage_resolutions[stage]
        for block in range(depth):
            hidden = _block(
                network,
                hidden,
                weights,
                f"{_PREFIX}.encoder.layers.{stage}.blocks.{block}",
                resolution=resolution,
                heads=heads,
                shift=0 if block % 2 == 0 else WINDOW_SIZE // 2,
            )
        normed = g.layer_norm(
            network,
            hidden,
            weights[f"{_STAGE_NORMS}.{stage}.weight"],
            weights[f"{_STAGE_NORMS}.{stage}.bias"],
            NORM_EPS,
        )
        features.append(g.nchw_from_tokens(network, normed, *resolution))
        if stage < len(DEPTHS) - 1:
            hidden = _patch_merging(
                network,
                hidden,
                weights,
                f"{_PREFIX}.encoder.layers.{stage}.downsample",
                resolution=resolution,
            )
    return features
