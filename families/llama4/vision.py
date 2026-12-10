# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Llama 4 vision tower, pixel-shuffle adapter, and multimodal projector graph."""

from __future__ import annotations

import math

import numpy as np
import tensorrt as trt

from .config import Llama4Config, VisionConfig
from .graph import EW, MATRIX, Graph
from .rope import vision_rope_tables


def _vision_attention(
    g: Graph,
    x: trt.ITensor,
    cos: trt.ITensor,
    sin: trt.ITensor,
    prefix: str,
    vcfg: VisionConfig,
) -> trt.ITensor:
    heads = vcfg.num_attention_heads
    head_dim = vcfg.head_dim
    tokens = vcfg.num_patches + 1
    q = g.reshape(g.linear(x, f"{prefix}.q_proj", bias=True), (tokens, heads, head_dim))
    k = g.reshape(g.linear(x, f"{prefix}.k_proj", bias=True), (tokens, heads, head_dim))
    v = g.reshape(g.linear(x, f"{prefix}.v_proj", bias=True), (tokens, heads, head_dim))
    q = g.complex_rope(q, cos, sin, heads=heads, head_dim=head_dim)
    k = g.complex_rope(k, cos, sin, heads=heads, head_dim=head_dim)
    q = g.transpose(q, (1, 0, 2))  # [heads, tokens, head_dim]
    k = g.transpose(k, (1, 0, 2))
    v = g.transpose(v, (1, 0, 2))

    divisor = math.sqrt(head_dim)
    # Bound both score operands so QK^T reduction over head_dim cannot overflow FP32.
    operand_bound = math.sqrt(float(np.finfo(np.float32).max) / (4.0 * float(head_dim)))
    q32 = g.mul(g.cast(q, trt.float32), g.scalar(1.0 / divisor, 3, trt.float32))
    q32 = g.binary(q32, g.scalar(operand_bound, 3, trt.float32), EW.MIN)
    q32 = g.binary(q32, g.scalar(-operand_bound, 3, trt.float32), EW.MAX)
    k32 = g.cast(k, trt.float32)
    k32 = g.binary(k32, g.scalar(operand_bound, 3, trt.float32), EW.MIN)
    k32 = g.binary(k32, g.scalar(-operand_bound, 3, trt.float32), EW.MAX)
    scores = g.matrix(q32, k32, MATRIX.TRANSPOSE)
    softmax = g.net.add_softmax(scores)
    softmax.axes = 1 << 2
    v32 = g.cast(v, trt.float32)
    v_bound = float(np.finfo(np.float32).max) / (4.0 * float(tokens))
    v32 = g.binary(v32, g.scalar(v_bound, 3, trt.float32), EW.MIN)
    v32 = g.binary(v32, g.scalar(-v_bound, 3, trt.float32), EW.MAX)
    context = g.matrix(softmax.get_output(0), v32)
    context = g.reshape(g.cast(context, x.dtype), (tokens, vcfg.hidden_size), before=(1, 0, 2))
    return g.linear(context, f"{prefix}.o_proj", bias=True)


def _pixel_shuffle(g: Graph, x: trt.ITensor, vcfg: VisionConfig) -> trt.ITensor:
    """Llama 4 pixel_shuffle adapted from Transformers v5.2.0 modeling_llama4.py (Apache 2.0; see NOTICE)."""
    grid = vcfg.grid_size
    r = vcfg.shuffle_factor
    hidden = vcfg.hidden_size
    out_grid = grid // r
    if r == 1:
        return x
    y = g.reshape(x, (grid, out_grid, hidden * r))
    y = g.transpose(y, (1, 0, 2))
    y = g.reshape(y, (out_grid, out_grid, hidden * r * r))
    y = g.transpose(y, (1, 0, 2))
    return g.reshape(y, (out_grid * out_grid, hidden * r * r))


def define_vision(g: Graph, cfg: Llama4Config) -> None:
    """Define single-tile ``[1, 3, H, W]`` BF16 -> ``[output_tokens, text_hidden]`` BF16."""
    vcfg = cfg.vision
    grid = vcfg.grid_size
    patch = vcfg.patch_size
    hidden = vcfg.hidden_size
    eps = vcfg.norm_eps

    pixels = g.net.add_input(
        "pixel_values", trt.bfloat16, (1, vcfg.num_channels, vcfg.image_size, vcfg.image_size)
    )
    # Match torch.nn.Unfold(kernel_size=patch, stride=patch).permute(0, 2, 1)
    unfolded = g.reshape(pixels, (vcfg.num_channels, grid, patch, grid, patch))
    unfolded = g.transpose(unfolded, (1, 3, 0, 2, 4))
    unfolded = g.reshape(unfolded, (vcfg.num_patches, vcfg.num_channels * patch * patch))
    x = g.linear(unfolded, "vision_model.patch_embedding.linear")

    cls = g.reshape(g.parameter("vision_model.class_embedding", 1, suffix=""), (1, hidden))
    x = g.concat([x, cls], axis=0)
    x = g.add(x, g.parameter("vision_model.positional_embedding_vlm", 2, suffix=""))
    x = g.layer_norm(x, "vision_model.layernorm_pre", eps)

    cos_np, sin_np = vision_rope_tables(vcfg)
    cos = g.constant(cos_np)
    sin = g.constant(sin_np)

    for layer_idx in range(vcfg.num_hidden_layers):
        p = f"vision_model.model.layers.{layer_idx}"
        h = g.layer_norm(x, f"{p}.input_layernorm", eps)
        x = g.add(x, _vision_attention(g, h, cos, sin, f"{p}.self_attn", vcfg))
        h = g.layer_norm(x, f"{p}.post_attention_layernorm", eps)
        mlp = g.linear(g.gelu(g.linear(h, f"{p}.mlp.fc1", bias=True)), f"{p}.mlp.fc2", bias=True)
        x = g.add(x, mlp)

    x = g.layer_norm(x, "vision_model.layernorm_post", eps)
    # Drop the trailing CLS token before pixel shuffle.
    x = g.net.add_slice(x, (0, 0), (vcfg.num_patches, hidden), (1, 1)).get_output(0)
    x = _pixel_shuffle(g, x, vcfg)
    x = g.gelu(g.linear(x, "vision_model.vision_adapter.mlp.fc1"))
    x = g.gelu(g.linear(x, "vision_model.vision_adapter.mlp.fc2"))
    x = g.linear(x, "multi_modal_projector.linear_1")
    g.output(x, "image_features")
