# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Aria vision tower (Idefics3VisionModel) and cross-attention multimodal projector."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .checkpoint import Checkpoint
from .config import ModelConfig, VisionConfig
from .graph import Graph

if TYPE_CHECKING:
    import tensorrt as trt

_PROJECTOR_LN_EPS = 1e-5


def load_vision(checkpoint: Checkpoint, config: ModelConfig) -> dict:
    """Load and shape-validate all vision tower and projector weights from ``checkpoint``."""
    v = config.vision
    vh, vi = v.hidden_size, v.intermediate_size
    th = config.text.hidden_size
    get = checkpoint.get

    def norm(prefix: str, width: int):
        return get(f"{prefix}.weight", (width,)), get(f"{prefix}.bias", (width,))

    def dense(prefix: str, out_w: int, in_w: int):
        return get(f"{prefix}.weight", (out_w, in_w)), get(f"{prefix}.bias", (out_w,))

    def attn(prefix: str):
        return {
            name: dense(f"{prefix}.{name}", vh, vh)
            for name in ("q_proj", "k_proj", "v_proj", "out_proj")
        }

    tower = "vision_tower"
    patch_weight = get(
        f"{tower}.embeddings.patch_embedding.weight",
        (vh, v.num_channels, v.patch_size, v.patch_size),
    )
    patch_bias = get(f"{tower}.embeddings.patch_embedding.bias", (vh,))
    positions = get(f"{tower}.embeddings.position_embedding.weight", (v.num_positions, vh))

    active_layers = config.active_vision_layers
    layers = []
    for i in range(v.num_hidden_layers):
        prefix = f"{tower}.encoder.layers.{i}"
        layer_weights = {
            "norm1": norm(f"{prefix}.layer_norm1", vh),
            "attn": attn(f"{prefix}.self_attn"),
            "norm2": norm(f"{prefix}.layer_norm2", vh),
            "fc1": dense(f"{prefix}.mlp.fc1", vi, vh),
            "fc2": dense(f"{prefix}.mlp.fc2", vh, vi),
        }
        if i < active_layers:
            layers.append(layer_weights)

    # Idefics3VisionTransformer records encoder hidden states before post_layernorm
    # (tie_last_hidden_states=False), so Aria's vision_feature_layer does not apply it.
    # Validate its shape when present in the checkpoint so unused-tensor checks stay exact.
    checkpoint.acknowledge_optional(f"{tower}.post_layernorm.weight", (vh,))
    checkpoint.acknowledge_optional(f"{tower}.post_layernorm.bias", (vh,))

    proj = "multi_modal_projector"
    cross = f"{proj}.cross_attn"
    in_proj_w = get(f"{cross}.multihead_attn.in_proj_weight", (3 * vh, vh))
    in_proj_b = get(f"{cross}.multihead_attn.in_proj_bias", (3 * vh,))
    return {
        "patch_weight": patch_weight.reshape(vh, v.num_channels * v.patch_size * v.patch_size),
        "patch_bias": patch_bias,
        "positions": positions,
        "layers": layers,
        "projector": {
            "query": get(f"{proj}.query", (config.max_projector_queries, vh)),
            "cross_norm_q": norm(f"{cross}.layer_norm", vh),
            "cross_norm_kv": norm(f"{cross}.layer_norm_kv", vh),
            "cross_q_proj": get(f"{cross}.q_proj.weight", (vh, vh)),
            "cross_k_proj": get(f"{cross}.k_proj.weight", (vh, vh)),
            "cross_v_proj": get(f"{cross}.v_proj.weight", (vh, vh)),
            "mha_wq": in_proj_w[0:vh],
            "mha_wk": in_proj_w[vh : 2 * vh],
            "mha_wv": in_proj_w[2 * vh : 3 * vh],
            "mha_bq": in_proj_b[0:vh],
            "mha_bk": in_proj_b[vh : 2 * vh],
            "mha_bv": in_proj_b[2 * vh : 3 * vh],
            "mha_out": dense(f"{cross}.multihead_attn.out_proj", vh, vh),
            "cross_linear": dense(f"{cross}.linear", vh, vh),
            "norm": norm(f"{proj}.layer_norm", vh),
            "ffn_in": get(f"{proj}.feed_forward.linear_in.weight", (th, vh)),
            "ffn_out": get(f"{proj}.feed_forward.linear_out.weight", (th, th)),
        },
    }


def _vision_attention(
    g: Graph,
    x: trt.ITensor,
    attn_weights: dict,
    vision: VisionConfig,
    num_patches: int,
    patch_mask: trt.ITensor,
) -> trt.ITensor:
    heads, head_dim = vision.num_attention_heads, vision.head_dim

    def project(name: str) -> trt.ITensor:
        y = g.linear(x, *attn_weights[name])
        return g.reshape(y, (1, num_patches, heads, head_dim), transpose=(0, 2, 1, 3))

    context = g.attention(
        project("q_proj"),
        project("k_proj"),
        project("v_proj"),
        head_dim**-0.5,
        patch_mask,
    )
    context = g.reshape(g.transpose(context, (0, 2, 1, 3)), (num_patches, vision.hidden_size))
    return g.linear(g.cast(context, x.dtype), *attn_weights["out_proj"])


def _encoder_layer(
    g: Graph,
    x: trt.ITensor,
    layer: dict,
    vision: VisionConfig,
    num_patches: int,
    patch_mask: trt.ITensor,
) -> trt.ITensor:
    eps = vision.layer_norm_eps
    normed = g.layer_norm(x, *layer["norm1"], eps)
    h = g.add(x, _vision_attention(g, normed, layer["attn"], vision, num_patches, patch_mask))
    mlp_in = g.layer_norm(h, *layer["norm2"], eps)
    inner = g.gelu_tanh(g.linear(mlp_in, *layer["fc1"]))
    return g.add(h, g.linear(inner, *layer["fc2"]))


def _projector(
    g: Graph,
    vision_hidden: trt.ITensor,
    proj: dict,
    config: ModelConfig,
    num_patches: int,
    patch_mask: trt.ITensor,
) -> trt.ITensor:
    v = config.vision
    heads, head_dim = v.num_attention_heads, v.head_dim
    query_num = config.processor.tokens_per_image

    queries = g.const(np.asarray(proj["query"])[:query_num])
    q_in = g.linear(g.layer_norm(queries, *proj["cross_norm_q"], _PROJECTOR_LN_EPS), proj["cross_q_proj"])
    kv_norm = g.layer_norm(vision_hidden, *proj["cross_norm_kv"], _PROJECTOR_LN_EPS)
    k_in = g.linear(kv_norm, proj["cross_k_proj"])
    v_in = g.linear(kv_norm, proj["cross_v_proj"])

    q = g.reshape(
        g.linear(q_in, proj["mha_wq"], proj["mha_bq"]),
        (1, query_num, heads, head_dim),
        transpose=(0, 2, 1, 3),
    )
    k = g.reshape(
        g.linear(k_in, proj["mha_wk"], proj["mha_bk"]),
        (1, num_patches, heads, head_dim),
        transpose=(0, 2, 1, 3),
    )
    val = g.reshape(
        g.linear(v_in, proj["mha_wv"], proj["mha_bv"]),
        (1, num_patches, heads, head_dim),
        transpose=(0, 2, 1, 3),
    )

    context = g.attention(q, k, val, head_dim**-0.5, patch_mask)
    context = g.reshape(g.transpose(context, (0, 2, 1, 3)), (query_num, v.hidden_size))
    attn_out = g.linear(g.cast(context, vision_hidden.dtype), *proj["mha_out"])
    attn_out = g.linear(attn_out, *proj["cross_linear"])

    normed = g.layer_norm(attn_out, *proj["norm"], _PROJECTOR_LN_EPS)
    ffn = g.gelu_tanh(g.linear(normed, proj["ffn_in"]))
    return g.linear(ffn, proj["ffn_out"])


def build_vision_network(
    network: trt.INetworkDefinition,
    weights: dict,
    config: ModelConfig,
    work: trt.DataType,
) -> Graph:
    """Build the static-shape vision + projector network for one padded image crop."""
    g = Graph(network, work)
    trt = g.trt
    v = config.vision
    proc = config.processor
    img_size = proc.max_image_size
    grid = proc.patch_grid_side
    num_patches = proc.num_patches
    patch = v.patch_size

    pixel_values = network.add_input("pixel_values", trt.float32, (1, v.num_channels, img_size, img_size))
    position_ids = network.add_input("position_ids", trt.int32, (num_patches,))
    patch_mask = network.add_input("patch_attention_mask", trt.float32, (1, 1, 1, num_patches))

    # Non-overlapping stride-P patch extraction equivalent to valid Conv2d(3, hidden, P, stride=P).
    pixels_work = g.cast(pixel_values, work)
    split = g.reshape(pixels_work, (v.num_channels, grid, patch, grid, patch))
    reordered = g.transpose(split, (1, 3, 0, 2, 4))
    patches = g.reshape(reordered, (num_patches, v.num_channels * patch * patch))

    x = g.linear(patches, weights["patch_weight"], weights["patch_bias"])
    x = g.add(x, g.gather(g.const(weights["positions"]), position_ids, 0))

    for layer in weights["layers"]:
        x = _encoder_layer(g, x, layer, v, num_patches, patch_mask)

    features = g.f32(_projector(g, x, weights["projector"], config, num_patches, patch_mask))
    features.name = "image_features"
    network.mark_output(features)
    return g
