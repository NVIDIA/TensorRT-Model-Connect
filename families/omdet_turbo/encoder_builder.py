# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hybrid encoder (channel projection, AIFI transformer, FPN, PAN) for OmDet-Turbo."""

from __future__ import annotations

import numpy as np

from .graph import Graph, fold_batch_norm, sine_position_embedding


def _conv_bn(
    g: Graph,
    x,
    weights: dict[str, np.ndarray],
    prefix: str,
    *,
    stride=(1, 1),
    padding=(0, 0),
    bn_eps: float,
    activation: str | None = None,
):
    folded_w, folded_b = fold_batch_norm(
        weights[f"{prefix}.conv.weight"],
        weights[f"{prefix}.norm.weight"],
        weights[f"{prefix}.norm.bias"],
        weights[f"{prefix}.norm.running_mean"],
        weights[f"{prefix}.norm.running_var"],
        bn_eps,
    )
    out = g.conv2d(x, folded_w, folded_b, stride=stride, padding=padding)
    if activation == "gelu":
        return g.gelu_erf(out)
    if activation == "silu":
        return g.silu(out)
    if activation is not None:
        raise ValueError(f"Unsupported conv activation: {activation!r}")
    return out


def _rep_vgg(g: Graph, x, weights: dict[str, np.ndarray], prefix: str, *, bn_eps: float):
    b1 = _conv_bn(g, x, weights, f"{prefix}.conv1", stride=(1, 1), padding=(1, 1), bn_eps=bn_eps)
    b2 = _conv_bn(g, x, weights, f"{prefix}.conv2", stride=(1, 1), padding=(0, 0), bn_eps=bn_eps)
    return g.silu(g.add(b1, b2))


def _csp_rep(g: Graph, x, weights: dict[str, np.ndarray], prefix: str, *, bn_eps: float, num_blocks: int = 3):
    h1 = _conv_bn(g, x, weights, f"{prefix}.conv1", stride=(1, 1), padding=(0, 0), bn_eps=bn_eps, activation="silu")
    for idx in range(num_blocks):
        h1 = _rep_vgg(g, h1, weights, f"{prefix}.bottlenecks.{idx}", bn_eps=bn_eps)
    h2 = _conv_bn(g, x, weights, f"{prefix}.conv2", stride=(1, 1), padding=(0, 0), bn_eps=bn_eps, activation="silu")
    return g.add(h1, h2)


def _aifi_encoder(g: Graph, feat, weights: dict[str, np.ndarray], prefix: str, cfg: dict):
    shape = tuple(int(v) for v in feat.shape)
    height, width = shape[2], shape[3]
    hidden = cfg["d_model"]
    heads = cfg["encoder_attention_heads"]
    head_dim = hidden // heads
    ln_eps = cfg["layer_norm_eps"]

    x = g.spatial_to_tokens(feat)
    pos_np = sine_position_embedding(height, width, hidden, cfg["positional_encoding_temperature"])
    pos = g.constant(pos_np, (1, height * width, hidden))

    for layer_idx in range(cfg["encoder_layers"]):
        lp = f"{prefix}.layers.{layer_idx}"
        residual = x
        qk_in = g.add(x, pos)
        q = g.linear(qk_in, weights[f"{lp}.self_attn.query.weight"], weights[f"{lp}.self_attn.query.bias"])
        k = g.linear(qk_in, weights[f"{lp}.self_attn.key.weight"], weights[f"{lp}.self_attn.key.bias"])
        v = g.linear(x, weights[f"{lp}.self_attn.value.weight"], weights[f"{lp}.self_attn.value.bias"])
        ctx = g.multihead_attention(q, k, v, num_heads=heads, head_dim=head_dim)
        attn_out = g.linear(ctx, weights[f"{lp}.self_attn.out_proj.weight"], weights[f"{lp}.self_attn.out_proj.bias"])
        x = g.layer_norm(
            g.add(residual, attn_out),
            weights[f"{lp}.self_attn_layer_norm.weight"],
            weights[f"{lp}.self_attn_layer_norm.bias"],
            ln_eps,
        )

        residual = x
        ffn = g.relu(g.linear(x, weights[f"{lp}.fc1.weight"], weights[f"{lp}.fc1.bias"]))
        ffn = g.linear(ffn, weights[f"{lp}.fc2.weight"], weights[f"{lp}.fc2.bias"])
        x = g.layer_norm(
            g.add(residual, ffn),
            weights[f"{lp}.final_layer_norm.weight"],
            weights[f"{lp}.final_layer_norm.bias"],
            ln_eps,
        )

    return g.tokens_to_spatial(x, height, width)


def build_hybrid_encoder(g: Graph, features: list, weights: dict[str, np.ndarray], cfg: dict) -> list:
    """Build OmDetTurboHybridEncoder, returning 3 NCHW multi-scale feature maps."""
    bn_eps = cfg["batch_norm_eps"]
    num_levels = len(features)

    # 1. Channel projections (Conv1x1 + BN, no activation).
    projected = []
    for idx, feat in enumerate(features):
        p = f"encoder.channel_projection_layers.{idx}"
        w, b = fold_batch_norm(
            weights[f"{p}.0.weight"],
            weights[f"{p}.1.weight"],
            weights[f"{p}.1.bias"],
            weights[f"{p}.1.running_mean"],
            weights[f"{p}.1.running_var"],
            bn_eps,
        )
        projected.append(g.conv2d(feat, w, b))

    # 2. AIFI transformer encoder on selected feature level(s).
    for enc_idx, level_idx in enumerate(cfg["encoder_projection_indices"]):
        projected[level_idx] = _aifi_encoder(
            g, projected[level_idx], weights, f"encoder.encoder.{enc_idx}", cfg
        )

    # 3. Top-down FPN (lateral 1x1 + GELU, nearest 2x upsample, CSPRep with SiLU).
    fpn_maps = [projected[-1]]
    for idx in range(num_levels - 1, 0, -1):
        slot = num_levels - 1 - idx
        feat_high = _conv_bn(
            g, fpn_maps[0], weights, f"encoder.lateral_convs.{slot}", stride=(1, 1), padding=(0, 0), bn_eps=bn_eps, activation="gelu"
        )
        fpn_maps[0] = feat_high
        feat_low = projected[idx - 1]
        low_shape = tuple(int(v) for v in feat_low.shape)
        up = g.resize_nearest(feat_high, low_shape[2], low_shape[3])
        merged = g.concat([up, feat_low], axis=1)
        fpn_maps.insert(0, _csp_rep(g, merged, weights, f"encoder.fpn_blocks.{slot}", bn_eps=bn_eps))

    # 4. Bottom-up PAN (downsample 3x3 s=2 + GELU, CSPRep with SiLU).
    pan_states = [fpn_maps[0]]
    for idx in range(num_levels - 1):
        down = _conv_bn(
            g, pan_states[-1], weights, f"encoder.downsample_convs.{idx}", stride=(2, 2), padding=(1, 1), bn_eps=bn_eps, activation="gelu"
        )
        merged = g.concat([down, fpn_maps[idx + 1]], axis=1)
        pan_states.append(_csp_rep(g, merged, weights, f"encoder.pan_blocks.{idx}", bn_eps=bn_eps))

    return pan_states
