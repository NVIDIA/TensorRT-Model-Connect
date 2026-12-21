# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``DiTTransformer2DModel`` graph for single-image class-conditional denoising."""

from __future__ import annotations

import numpy as np
import tensorrt as trt

from .checkpoint import TransformerConfig
from .embeddings import sincos_2d_pos_embed, timestep_frequencies
from .graph_ops import Graph

ADA_NORM_EPS = 1e-6


def _split_heads(g: Graph, tensor: trt.ITensor, heads: int) -> trt.ITensor:
    batch, tokens, dim = tensor.shape
    return g.transpose(g.reshape(tensor, (batch, tokens, heads, dim // heads)), (0, 2, 1, 3))


def _self_attention(
    g: Graph,
    weights: dict[str, np.ndarray],
    x32: trt.ITensor,
    prefix: str,
    heads: int,
    attention_bias: bool,
) -> trt.ITensor:
    q_bias = weights[f"{prefix}.to_q.bias"] if attention_bias else None
    k_bias = weights[f"{prefix}.to_k.bias"] if attention_bias else None
    v_bias = weights[f"{prefix}.to_v.bias"] if attention_bias else None

    q = _split_heads(
        g, g.linear(x32, weights[f"{prefix}.to_q.weight"], q_bias, out_dtype=trt.float32), heads
    )
    k = _split_heads(
        g, g.linear(x32, weights[f"{prefix}.to_k.weight"], k_bias, out_dtype=trt.float32), heads
    )
    v = _split_heads(
        g, g.linear(x32, weights[f"{prefix}.to_v.weight"], v_bias, out_dtype=trt.float32), heads
    )

    batch, _, tokens, head_dim = q.shape
    attended = g.explicit_attention(q, k, v, out_dtype=trt.float32)
    merged = g.reshape(g.transpose(attended, (0, 2, 1, 3)), (batch, tokens, heads * head_dim))
    return g.linear(
        merged,
        weights[f"{prefix}.to_out.0.weight"],
        weights[f"{prefix}.to_out.0.bias"],
        out_dtype=trt.float32,
    )


def _feed_forward(
    g: Graph,
    weights: dict[str, np.ndarray],
    x32: trt.ITensor,
    prefix: str,
    activation_fn: str,
) -> trt.ITensor:
    hidden = g.linear(
        x32,
        weights[f"{prefix}.net.0.proj.weight"],
        weights[f"{prefix}.net.0.proj.bias"],
        out_dtype=trt.float32,
    )
    activated = g.gelu(hidden, activation_fn, out_dtype=trt.float32)
    # In FP16, run the 4*D -> D down-projection in FP32 so channel sums never overflow 65504.
    down_dtype = trt.float32 if g.precision == "fp16" else g.dtype
    return g.linear(
        activated,
        weights[f"{prefix}.net.2.weight"],
        weights[f"{prefix}.net.2.bias"],
        dtype=down_dtype,
        out_dtype=trt.float32,
    )


def _conditioning(
    g: Graph,
    weights: dict[str, np.ndarray],
    prefix: str,
    time_sinusoid: trt.ITensor,
    class_labels: trt.ITensor,
) -> trt.ITensor:
    t_hidden = g.linear(
        time_sinusoid,
        weights[f"{prefix}.timestep_embedder.linear_1.weight"],
        weights[f"{prefix}.timestep_embedder.linear_1.bias"],
        dtype=trt.float32,
        out_dtype=trt.float32,
    )
    t_emb = g.linear(
        g.silu(t_hidden, out_dtype=trt.float32),
        weights[f"{prefix}.timestep_embedder.linear_2.weight"],
        weights[f"{prefix}.timestep_embedder.linear_2.bias"],
        dtype=trt.float32,
        out_dtype=trt.float32,
    )
    class_table = g.constant(
        weights[f"{prefix}.class_embedder.embedding_table.weight"], trt.float32
    )
    c_emb = g.network.add_gather(class_table, class_labels, 0).get_output(0)
    return g.add(t_emb, c_emb)


def _modulate(
    g: Graph, norm_x32: trt.ITensor, shift32: trt.ITensor, scale32: trt.ITensor
) -> trt.ITensor:
    one = g.scalar(1.0, scale32)
    return g.add(g.mul(norm_x32, g.add(one, scale32)), shift32)


def build_denoiser_network(
    g: Graph,
    weights: dict[str, np.ndarray],
    cfg: TransformerConfig,
) -> None:
    network = g.network
    latent_size = cfg.sample_size
    grid = cfg.grid_size
    tokens = grid * grid
    dim = cfg.inner_dim

    latents = network.add_input(
        "latents", trt.float32, (1, cfg.in_channels, latent_size, latent_size)
    )
    timestep = network.add_input("timestep", trt.int32, (1,))
    class_labels_raw = network.add_input("class_labels", trt.int32, (1,))
    zero_i32 = g.constant(np.array([0], dtype=np.int32), trt.int32)
    max_cls_i32 = g.constant(np.array([cfg.num_embeds_ada_norm], dtype=np.int32), trt.int32)
    class_labels = network.add_elementwise(
        network.add_elementwise(
            class_labels_raw, zero_i32, trt.ElementWiseOperation.MAX
        ).get_output(0),
        max_cls_i32,
        trt.ElementWiseOperation.MIN,
    ).get_output(0)

    patches = g.conv2d(
        latents,
        weights["pos_embed.proj.weight"],
        weights["pos_embed.proj.bias"],
        padding=0,
        stride=cfg.patch_size,
        out_dtype=trt.float32,
    )
    hidden = g.transpose(g.reshape(patches, (1, dim, tokens)), (0, 2, 1))
    pos_embed = g.constant(
        sincos_2d_pos_embed(dim, grid, grid, base_size=grid),
        trt.float32,
    )
    hidden = g.add(hidden, pos_embed)

    # Compute sinusoidal timestep features directly from float32(timestep) so the plan has no
    # schedule-length lookup table that could disagree with runtime.json.
    t_angles = g.mul(
        g.reshape(g.cast(timestep, trt.float32), (1, 1)),
        g.constant(timestep_frequencies(256), trt.float32),
    )
    concat = network.add_concatenation(
        [
            g.unary(t_angles, trt.UnaryOperation.COS),
            g.unary(t_angles, trt.UnaryOperation.SIN),
        ]
    )
    concat.axis = 1
    time_sinusoid = concat.get_output(0)

    block0_cond: trt.ITensor | None = None
    for layer_idx in range(cfg.num_layers):
        block = f"transformer_blocks.{layer_idx}"
        cond = _conditioning(g, weights, f"{block}.norm1.emb", time_sinusoid, class_labels)
        if layer_idx == 0:
            block0_cond = cond
        ada_params = g.linear(
            g.silu(cond, out_dtype=trt.float32),
            weights[f"{block}.norm1.linear.weight"],
            weights[f"{block}.norm1.linear.bias"],
            dtype=trt.float32,
            out_dtype=trt.float32,
        )
        ada_params = g.reshape(ada_params, (1, 1, 6 * dim))
        chunks = [g.slice(ada_params, (0, 0, i * dim), (1, 1, dim)) for i in range(6)]
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = chunks

        norm1 = g.layer_norm(hidden, ADA_NORM_EPS, out_dtype=trt.float32)
        attn_in = _modulate(g, norm1, shift_msa, scale_msa)
        attn_out = _self_attention(
            g, weights, attn_in, f"{block}.attn1", cfg.num_attention_heads, cfg.attention_bias
        )
        hidden = g.add(hidden, g.mul(gate_msa, attn_out))

        norm3 = g.layer_norm(hidden, cfg.norm_eps, out_dtype=trt.float32)
        mlp_in = _modulate(g, norm3, shift_mlp, scale_mlp)
        mlp_out = _feed_forward(g, weights, mlp_in, f"{block}.ff", cfg.activation_fn)
        hidden = g.add(hidden, g.mul(gate_mlp, mlp_out))

    assert block0_cond is not None
    final_mod = g.linear(
        g.silu(block0_cond, out_dtype=trt.float32),
        weights["proj_out_1.weight"],
        weights["proj_out_1.bias"],
        dtype=trt.float32,
        out_dtype=trt.float32,
    )
    final_mod = g.reshape(final_mod, (1, 1, 2 * dim))
    final_shift = g.slice(final_mod, (0, 0, 0), (1, 1, dim))
    final_scale = g.slice(final_mod, (0, 0, dim), (1, 1, dim))

    norm_out = g.layer_norm(hidden, ADA_NORM_EPS, out_dtype=trt.float32)
    modulated_out = _modulate(g, norm_out, final_shift, final_scale)
    patch_out = g.linear(
        modulated_out,
        weights["proj_out_2.weight"],
        weights["proj_out_2.bias"],
        dtype=trt.float32,
        out_dtype=trt.float32,
    )

    p = cfg.patch_size
    reshaped = g.reshape(patch_out, (1, grid, grid, p, p, cfg.out_channels))
    unpatchified = g.reshape(
        g.transpose(reshaped, (0, 5, 1, 3, 2, 4)),
        (1, cfg.out_channels, latent_size, latent_size),
    )
    if cfg.out_channels != cfg.in_channels:
        epsilon = g.slice(
            unpatchified, (0, 0, 0, 0), (1, cfg.in_channels, latent_size, latent_size)
        )
    else:
        epsilon = unpatchified
    epsilon = g.cast(epsilon, trt.float32)
    epsilon.name = "epsilon"
    network.mark_output(epsilon)
