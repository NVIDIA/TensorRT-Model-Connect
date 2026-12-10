# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""timm Swin-Tiny vision backbone builder for OmDet-Turbo."""

from __future__ import annotations

import math

import numpy as np

from .graph import Graph, relative_position_index, shifted_window_mask

SWIN_PREFIX = "vision_backbone.vision_backbone._backbone"
# timm SwinTransformer constructs nn.LayerNorm with PyTorch's default epsilon (1e-5),
# independent of OmDetTurboConfig.layer_norm_eps (which applies to vision_backbone.layer_norms).
_TIMM_SWIN_LN_EPS = 1.0e-5


def _rel_pos_bias(table: np.ndarray, rel_index: np.ndarray, heads: int, area: int) -> np.ndarray:
    flat = rel_index.reshape(-1)
    gathered = np.asarray(table, dtype=np.float32)[flat]
    return np.ascontiguousarray(gathered.reshape(area, area, heads).transpose(2, 0, 1))


def _window_attention(
    g: Graph,
    x,
    weights: dict[str, np.ndarray],
    prefix: str,
    *,
    heads: int,
    window: int,
    rel_index: np.ndarray,
    attn_mask: np.ndarray | None,
):
    shape = tuple(int(v) for v in x.shape)
    padded_h, padded_w, channels = shape[1], shape[2], shape[3]
    win_h = padded_h // window
    win_w = padded_w // window
    num_win = win_h * win_w
    area = window * window
    head_dim = channels // heads

    # [1, Hp, Wp, C] -> [num_win, area, C]
    tokens = g.shuffle(x, reshape=(win_h, window, win_w, window, channels), second=(0, 2, 1, 3, 4))
    tokens = g.shuffle(tokens, reshape=(num_win, area, channels))

    qkv = g.linear(tokens, weights[f"{prefix}.attn.qkv.weight"], weights[f"{prefix}.attn.qkv.bias"])
    qkv = g.shuffle(qkv, reshape=(num_win, area, 3, heads, head_dim), second=(2, 0, 3, 1, 4))
    q = g.shuffle(g.slice(qkv, (0, 0, 0, 0, 0), (1, num_win, heads, area, head_dim)), reshape=(num_win, heads, area, head_dim))
    k = g.shuffle(g.slice(qkv, (1, 0, 0, 0, 0), (1, num_win, heads, area, head_dim)), reshape=(num_win, heads, area, head_dim))
    v = g.shuffle(g.slice(qkv, (2, 0, 0, 0, 0), (1, num_win, heads, area, head_dim)), reshape=(num_win, heads, area, head_dim))

    q = g.mul(q, g.scalar(1.0 / math.sqrt(head_dim), 4))
    scores = g.matmul(q, k, transpose_b=True)

    bias = _rel_pos_bias(weights[f"{prefix}.attn.relative_position_bias_table"], rel_index, heads, area)
    if attn_mask is not None:
        combined = bias[None, :, :, :] + attn_mask[:, None, :, :]
        scores = g.add(scores, g.constant(combined, (num_win, heads, area, area)))
    else:
        scores = g.add(scores, g.constant(bias, (1, heads, area, area)))

    probs = g.softmax(scores, axis=3)
    ctx = g.matmul(probs, v, transpose_b=False)
    merged = g.shuffle(ctx, first=(0, 2, 1, 3), reshape=(num_win, area, channels))
    out = g.linear(merged, weights[f"{prefix}.attn.proj.weight"], weights[f"{prefix}.attn.proj.bias"])
    out = g.shuffle(out, reshape=(win_h, win_w, window, window, channels), second=(0, 2, 1, 3, 4))
    return g.shuffle(out, reshape=(1, padded_h, padded_w, channels))


def _block(
    g: Graph,
    x,
    weights: dict[str, np.ndarray],
    prefix: str,
    *,
    heads: int,
    window: int,
    shift: int,
    eps: float,
    rel_index: np.ndarray,
):
    shape = tuple(int(v) for v in x.shape)
    height, width = shape[1], shape[2]
    padded_h = int(math.ceil(height / window)) * window
    padded_w = int(math.ceil(width / window)) * window

    residual = x
    h = g.layer_norm(x, weights[f"{prefix}.norm1.weight"], weights[f"{prefix}.norm1.bias"], eps)
    # timm SwinTransformerBlock rolls before padding and crops before unrolling.
    if shift:
        h = g.roll_hwc(h, -shift, -shift)
    h = g.pad_hwc(h, padded_h, padded_w)
    mask = shifted_window_mask(padded_h, padded_w, window, shift) if shift else None
    h = _window_attention(g, h, weights, prefix, heads=heads, window=window, rel_index=rel_index, attn_mask=mask)
    h = g.crop_hwc(h, height, width)
    if shift:
        h = g.roll_hwc(h, shift, shift)
    x = g.add(residual, h)

    residual = x
    h = g.layer_norm(x, weights[f"{prefix}.norm2.weight"], weights[f"{prefix}.norm2.bias"], eps)
    h = g.linear(h, weights[f"{prefix}.mlp.fc1.weight"], weights[f"{prefix}.mlp.fc1.bias"])
    h = g.gelu_erf(h)
    h = g.linear(h, weights[f"{prefix}.mlp.fc2.weight"], weights[f"{prefix}.mlp.fc2.bias"])
    return g.add(residual, h)


def _patch_merging(g: Graph, x, weights: dict[str, np.ndarray], prefix: str, eps: float):
    shape = tuple(int(v) for v in x.shape)
    height, width, channels = shape[1], shape[2], shape[3]
    padded_h = height + (height % 2)
    padded_w = width + (width % 2)
    x = g.pad_hwc(x, padded_h, padded_w)
    out_h, out_w = padded_h // 2, padded_w // 2

    def quad(r: int, c: int):
        return g.slice(x, (0, r, c, 0), (1, out_h, out_w, channels), (1, 2, 2, 1))

    # timm PatchMerging permute(0, 1, 3, 4, 2, 5): (0,0), (1,0), (0,1), (1,1).
    merged = g.concat([quad(0, 0), quad(1, 0), quad(0, 1), quad(1, 1)], axis=3)
    normed = g.layer_norm(merged, weights[f"{prefix}.norm.weight"], weights[f"{prefix}.norm.bias"], eps)
    return g.linear(normed, weights[f"{prefix}.reduction.weight"], bias=None)


def build_vision_backbone(g: Graph, pixel_values, weights: dict[str, np.ndarray], cfg: dict) -> list:
    """Build timm Swin-Tiny + OmDetTurboVisionBackbone post-stage LayerNorms, returning NCHW features."""
    swin = cfg["swin"]
    patch = swin["patch_size"]
    window = swin["window_size"]
    depths = swin["depths"]
    num_heads = swin["num_heads"]
    out_indices = swin["out_indices"]
    post_eps = cfg["layer_norm_eps"]
    rel_index = relative_position_index(window)

    # Patch embedding: NCHW -> NHWC -> LayerNorm.
    x = g.conv2d(
        pixel_values,
        weights[f"{SWIN_PREFIX}.patch_embed.proj.weight"],
        weights[f"{SWIN_PREFIX}.patch_embed.proj.bias"],
        stride=(patch, patch),
    )
    x = g.shuffle(x, first=(0, 2, 3, 1))
    x = g.layer_norm(
        x,
        weights[f"{SWIN_PREFIX}.patch_embed.norm.weight"],
        weights[f"{SWIN_PREFIX}.patch_embed.norm.bias"],
        _TIMM_SWIN_LN_EPS,
    )

    outputs = []
    for stage, depth in enumerate(depths):
        stage_prefix = f"{SWIN_PREFIX}.layers_{stage}"
        if stage > 0:
            x = _patch_merging(g, x, weights, f"{stage_prefix}.downsample", _TIMM_SWIN_LN_EPS)
        for block_idx in range(depth):
            shift = window // 2 if (block_idx % 2 == 1) else 0
            x = _block(
                g,
                x,
                weights,
                f"{stage_prefix}.blocks.{block_idx}",
                heads=num_heads[stage],
                window=window,
                shift=shift,
                eps=_TIMM_SWIN_LN_EPS,
                rel_index=rel_index,
            )
        if stage in out_indices:
            out_slot = out_indices.index(stage)
            normed = g.layer_norm(
                x,
                weights[f"vision_backbone.layer_norms.{out_slot}.weight"],
                weights[f"vision_backbone.layer_norms.{out_slot}.bias"],
                post_eps,
            )
            outputs.append(g.shuffle(normed, first=(0, 3, 1, 2)))
    return outputs
