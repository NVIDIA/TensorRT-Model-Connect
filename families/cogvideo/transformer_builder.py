# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CogVideoXTransformer3DModel TensorRT graph.

Engine I/O:
- ``hidden_states``: ``[1, T_lat, C_in, H_lat, W_lat]`` float32
- ``encoder_hidden_states``: ``[1, L, text_embed_dim]`` float32
- ``timestep_embedding``: ``[1, inner_dim]`` float32
- ``noise_pred`` (output): ``[1, T_lat, C_out, H_lat, W_lat]`` float32

Batch size is 1; classifier-free guidance runs unconditional and conditional
passes sequentially to bound peak device memory.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from .checkpoint import SafetensorsDirectory, TransformerConfig

if TYPE_CHECKING:
    import tensorrt as trt

    from .graph_ops import Graph

_QK_NORM_EPS = 1e-6
# FP16 builds run the attention output and feed-forward down projections with the weight
# scaled by 1/32 and multiply the result by 32 in FP32: their outputs can pass the FP16 range
# (65504) before the gated residual add, which runs in FP32.
_RESIDUAL_PROJECTION_SCALE = 32.0


def expected_transformer_tensors(config: TransformerConfig) -> dict[str, tuple[int, ...]]:
    """Exact tensor names and shapes required in ``transformer/`` safetensors."""
    d = config.inner_dim
    p = config.patch_size
    t_dim = config.time_embed_dim
    out_dim = p * p * config.out_channels
    expected: dict[str, tuple[int, ...]] = {
        "patch_embed.proj.weight": (d, config.in_channels, p, p),
        "patch_embed.text_proj.weight": (d, config.text_embed_dim),
        "patch_embed.text_proj.bias": (d,),
        "time_embedding.linear_1.weight": (t_dim, d),
        "time_embedding.linear_1.bias": (t_dim,),
        "time_embedding.linear_2.weight": (t_dim, t_dim),
        "time_embedding.linear_2.bias": (t_dim,),
        "norm_final.weight": (d,),
        "norm_final.bias": (d,),
        "norm_out.linear.weight": (2 * d, t_dim),
        "norm_out.linear.bias": (2 * d,),
        "norm_out.norm.weight": (d,),
        "norm_out.norm.bias": (d,),
        "proj_out.weight": (out_dim, d),
        "proj_out.bias": (out_dim,),
    }
    if config.patch_bias:
        expected["patch_embed.proj.bias"] = (d,)
    for index in range(config.num_layers):
        prefix = f"transformer_blocks.{index}"
        for norm_name in ("norm1", "norm2"):
            expected[f"{prefix}.{norm_name}.linear.weight"] = (6 * d, t_dim)
            expected[f"{prefix}.{norm_name}.linear.bias"] = (6 * d,)
            expected[f"{prefix}.{norm_name}.norm.weight"] = (d,)
            expected[f"{prefix}.{norm_name}.norm.bias"] = (d,)
        for proj in ("to_q", "to_k", "to_v"):
            expected[f"{prefix}.attn1.{proj}.weight"] = (d, d)
            if config.attention_bias:
                expected[f"{prefix}.attn1.{proj}.bias"] = (d,)
        expected[f"{prefix}.attn1.norm_q.weight"] = (config.head_dim,)
        expected[f"{prefix}.attn1.norm_q.bias"] = (config.head_dim,)
        expected[f"{prefix}.attn1.norm_k.weight"] = (config.head_dim,)
        expected[f"{prefix}.attn1.norm_k.bias"] = (config.head_dim,)
        expected[f"{prefix}.attn1.to_out.0.weight"] = (d, d)
        expected[f"{prefix}.attn1.to_out.0.bias"] = (d,)
        expected[f"{prefix}.ff.net.0.proj.weight"] = (4 * d, d)
        expected[f"{prefix}.ff.net.0.proj.bias"] = (4 * d,)
        expected[f"{prefix}.ff.net.2.weight"] = (d, 4 * d)
        expected[f"{prefix}.ff.net.2.bias"] = (d,)
    return expected


def _sincos_1d(embed_dim: int, positions: np.ndarray) -> np.ndarray:
    """Diffusers ``get_1d_sincos_pos_embed_from_grid`` in float64."""
    if embed_dim % 2 != 0:
        raise ValueError(f"embed_dim ({embed_dim}) must be even")
    half = embed_dim // 2
    omega = np.arange(half, dtype=np.float64) / float(half)
    omega = 1.0 / (10000.0**omega)
    outer = np.outer(positions.reshape(-1).astype(np.float64), omega)
    return np.concatenate([np.sin(outer), np.cos(outer)], axis=1)


def sincos_3d_pos_embed(
    config: TransformerConfig,
    latent_frames: int,
    latent_height: int,
    latent_width: int,
    text_length: int,
) -> np.ndarray:
    """Joint ``[1, text_length + T*H_p*W_p, inner_dim]`` 3D sinusoidal position embedding."""
    post_h = latent_height // config.patch_size
    post_w = latent_width // config.patch_size
    embed_dim = config.inner_dim
    embed_dim_spatial = 3 * embed_dim // 4
    embed_dim_temporal = embed_dim // 4

    grid_h = np.arange(post_h, dtype=np.float32) / np.float32(config.spatial_interpolation_scale)
    grid_w = np.arange(post_w, dtype=np.float32) / np.float32(config.spatial_interpolation_scale)
    mesh_w, mesh_h = np.meshgrid(grid_w, grid_h, indexing="xy")
    emb_w = _sincos_1d(embed_dim_spatial // 2, mesh_w)
    emb_h = _sincos_1d(embed_dim_spatial // 2, mesh_h)
    pos_spatial = np.concatenate([emb_w, emb_h], axis=1)  # [H_p * W_p, 3D/4]

    grid_t = np.arange(latent_frames, dtype=np.float32) / np.float32(
        config.temporal_interpolation_scale
    )
    pos_temporal = _sincos_1d(embed_dim_temporal, grid_t)  # [T, D/4]

    # Broadcast directly into preallocated FP32 output to avoid multi-GiB FP64 temporaries.
    total_patches = latent_frames * post_h * post_w
    joint = np.zeros((1, text_length + total_patches, embed_dim), dtype=np.float32)
    video_view = joint[0, text_length:, :].reshape(latent_frames, post_h * post_w, embed_dim)
    video_view[:, :, :embed_dim_temporal] = pos_temporal[:, None, :].astype(np.float32)
    video_view[:, :, embed_dim_temporal:] = pos_spatial[None, :, :].astype(np.float32)
    return joint


def _modulate(
    graph: Graph,
    tensor: trt.ITensor,
    weight: np.ndarray,
    bias: np.ndarray,
    scale: trt.ITensor,
    shift: trt.ITensor,
    eps: float,
) -> trt.ITensor:
    """``LayerNorm(x) * (1 + scale) + shift`` evaluated in FP32, cast to compute dtype."""
    import tensorrt as trt

    normed = graph.layer_norm(tensor, weight, bias, eps, output_dtype=trt.float32)
    scale_f32 = graph.cast(scale, trt.float32)
    shift_f32 = graph.cast(shift, trt.float32)
    modulated = graph.add(
        graph.mul(normed, graph.add(graph.scalar(1.0, scale_f32), scale_f32)),
        shift_f32,
    )
    return graph.cast(modulated, graph.dtype)


def _gated_residual(
    graph: Graph,
    residual: trt.ITensor,
    gate: trt.ITensor,
    update: trt.ITensor,
) -> trt.ITensor:
    """``residual + gate * update`` kept in FP32 across blocks to prevent FP16 residual overflow."""
    import tensorrt as trt

    res_f32 = graph.cast(residual, trt.float32)
    gate_f32 = graph.cast(gate, trt.float32)
    upd_f32 = graph.cast(update, trt.float32)
    return graph.add(res_f32, graph.mul(gate_f32, upd_f32))


def build_transformer_network(
    graph: Graph,
    weights: SafetensorsDirectory,
    config: TransformerConfig,
    latent_frames: int,
    latent_height: int,
    latent_width: int,
    text_length: int,
    quant=None,
) -> None:
    """Build the strongly typed CogVideoX 3D DiT denoiser network.

    ``quant`` (a ``quantization.QuantContext``) turns the block projections it names into
    FP8 GEMMs; without it the network is unchanged.
    """
    import tensorrt as trt

    weights.require_tensors(expected_transformer_tensors(config))
    network = graph.network
    compute = graph.dtype
    p = config.patch_size
    if latent_height % p != 0 or latent_width % p != 0:
        raise ValueError(
            f"latent size ({latent_height}, {latent_width}) must be divisible by patch_size={p}"
        )
    h_p = latent_height // p
    w_p = latent_width // p
    num_patches = latent_frames * h_p * w_p
    seq_len = text_length + num_patches
    d = config.inner_dim
    heads = config.num_heads
    head_dim = config.head_dim

    hidden_in = network.add_input(
        "hidden_states", trt.float32, (1, latent_frames, config.in_channels, latent_height, latent_width)
    )
    text_in = network.add_input(
        "encoder_hidden_states", trt.float32, (1, text_length, config.text_embed_dim)
    )
    t_emb_in = network.add_input("timestep_embedding", trt.float32, (1, d))

    # 1. Timestep MLP (Sinusoidal embedding is computed on host in FP32, then cast to compute).
    t_emb = graph.cast(t_emb_in, compute)
    emb = graph.linear(
        t_emb,
        weights["time_embedding.linear_1.weight"],
        weights["time_embedding.linear_1.bias"],
    )
    emb = graph.silu(emb)
    emb = graph.linear(
        emb,
        weights["time_embedding.linear_2.weight"],
        weights["time_embedding.linear_2.bias"],
    )

    # 2. Patch and text embedding + 3D sinusoidal position embedding.
    text_embeds = graph.linear(
        graph.cast(text_in, compute),
        weights["patch_embed.text_proj.weight"],
        weights["patch_embed.text_proj.bias"],
    )
    image_flat = graph.reshape(
        graph.cast(hidden_in, compute),
        (latent_frames, config.in_channels, latent_height, latent_width),
    )
    patch_bias = weights["patch_embed.proj.bias"] if config.patch_bias else None
    image_embeds = graph.conv2d(
        image_flat,
        weights["patch_embed.proj.weight"],
        patch_bias,
        stride=p,
        padding=0,
    )
    image_embeds = graph.reshape(image_embeds, (1, latent_frames, d, h_p * w_p))
    image_embeds = graph.transpose(image_embeds, (0, 1, 3, 2))
    image_embeds = graph.reshape(image_embeds, (1, num_patches, d))

    embeds = graph.concat([text_embeds, image_embeds], axis=1)
    pos_embed = graph.constant(
        sincos_3d_pos_embed(config, latent_frames, latent_height, latent_width, text_length),
        compute,
    )
    embeds = graph.add(embeds, pos_embed)
    encoder_hidden_states = graph.slice(embeds, (0, 0, 0), (1, text_length, d))
    hidden_states = graph.slice(embeds, (0, text_length, 0), (1, num_patches, d))

    q_scale_val = 1.0 / math.sqrt(float(head_dim))

    def project(tensor, name: str, bias: np.ndarray | None, weight_multiplier: float = 1.0):
        weight = weights[f"{name}.weight"]
        if quant is not None and quant.quantized(name):
            return quant.linear(graph, tensor, weight, bias, name, weight_multiplier)
        if weight_multiplier != 1.0:
            weight = np.asarray(weight, dtype=np.float32) * np.float32(weight_multiplier)
        return graph.linear(tensor, weight, bias)

    def residual_project(tensor, name: str):
        """A projection that feeds the gated FP32 residual stream."""
        bias = weights[f"{name}.bias"]
        if compute != trt.float16:
            return project(tensor, name, bias)
        scale = _RESIDUAL_PROJECTION_SCALE
        product = graph.cast(project(tensor, name, None, 1.0 / scale), trt.float32)
        product = graph.mul(product, graph.scalar(scale, product))
        return graph.add(product, graph.constant(bias.reshape(1, 1, -1), trt.float32))

    # 3. Spatio-temporal transformer blocks.
    for index in range(config.num_layers):
        prefix = f"transformer_blocks.{index}"

        # norm1: CogVideoXLayerNormZero -> 6 chunks (shift, scale, gate, enc_shift, enc_scale, enc_gate)
        mod1 = graph.linear(
            graph.silu(emb),
            weights[f"{prefix}.norm1.linear.weight"],
            weights[f"{prefix}.norm1.linear.bias"],
        )
        shift, scale, gate, enc_shift, enc_scale, enc_gate = (
            graph.reshape(graph.slice(mod1, (0, chunk * d), (1, d)), (1, 1, d))
            for chunk in range(6)
        )
        norm_h = _modulate(
            graph,
            hidden_states,
            weights[f"{prefix}.norm1.norm.weight"],
            weights[f"{prefix}.norm1.norm.bias"],
            scale,
            shift,
            config.norm_eps,
        )
        norm_e = _modulate(
            graph,
            encoder_hidden_states,
            weights[f"{prefix}.norm1.norm.weight"],
            weights[f"{prefix}.norm1.norm.bias"],
            enc_scale,
            enc_shift,
            config.norm_eps,
        )

        # Joint attention across [encoder_hidden_states, hidden_states]
        joint = graph.concat([norm_e, norm_h], axis=1)
        q, k, v = (
            project(
                joint,
                f"{prefix}.attn1.{proj}",
                weights[f"{prefix}.attn1.{proj}.bias"] if config.attention_bias else None,
            )
            for proj in ("to_q", "to_k", "to_v")
        )
        q, k, v = (
            graph.transpose(graph.reshape(item, (1, seq_len, heads, head_dim)), (0, 2, 1, 3))
            for item in (q, k, v)
        )
        q = graph.layer_norm(
            q,
            weights[f"{prefix}.attn1.norm_q.weight"],
            weights[f"{prefix}.attn1.norm_q.bias"],
            _QK_NORM_EPS,
        )
        k = graph.layer_norm(
            k,
            weights[f"{prefix}.attn1.norm_k.weight"],
            weights[f"{prefix}.attn1.norm_k.bias"],
            _QK_NORM_EPS,
        )
        q = graph.mul(q, graph.scalar(q_scale_val, q))
        fused_head_supported = 16 <= head_dim <= 256 and head_dim % 8 == 0
        if compute in (trt.float16, trt.bfloat16) and not fused_head_supported:
            attended = graph.fp32_attention(q, k, v)
        else:
            attended = graph.attention(q, k, v)
        attended = graph.reshape(graph.transpose(attended, (0, 2, 1, 3)), (1, seq_len, d))
        attended = residual_project(attended, f"{prefix}.attn1.to_out.0")
        attn_e = graph.slice(attended, (0, 0, 0), (1, text_length, d))
        attn_h = graph.slice(attended, (0, text_length, 0), (1, num_patches, d))
        hidden_states = _gated_residual(graph, hidden_states, gate, attn_h)
        encoder_hidden_states = _gated_residual(graph, encoder_hidden_states, enc_gate, attn_e)

        # norm2: CogVideoXLayerNormZero
        mod2 = graph.linear(
            graph.silu(emb),
            weights[f"{prefix}.norm2.linear.weight"],
            weights[f"{prefix}.norm2.linear.bias"],
        )
        shift_ff, scale_ff, gate_ff, enc_shift_ff, enc_scale_ff, enc_gate_ff = (
            graph.reshape(graph.slice(mod2, (0, chunk * d), (1, d)), (1, 1, d))
            for chunk in range(6)
        )
        norm_h = _modulate(
            graph,
            hidden_states,
            weights[f"{prefix}.norm2.norm.weight"],
            weights[f"{prefix}.norm2.norm.bias"],
            scale_ff,
            shift_ff,
            config.norm_eps,
        )
        norm_e = _modulate(
            graph,
            encoder_hidden_states,
            weights[f"{prefix}.norm2.norm.weight"],
            weights[f"{prefix}.norm2.norm.bias"],
            enc_scale_ff,
            enc_shift_ff,
            config.norm_eps,
        )

        # Feed-forward (GELU-tanh in FP32)
        ff_in = graph.concat([norm_e, norm_h], axis=1)
        ff_mid = project(
            ff_in,
            f"{prefix}.ff.net.0.proj",
            weights[f"{prefix}.ff.net.0.proj.bias"],
        )
        ff_mid = graph.gelu_tanh(ff_mid)
        ff_out = residual_project(ff_mid, f"{prefix}.ff.net.2")
        ff_e = graph.slice(ff_out, (0, 0, 0), (1, text_length, d))
        ff_h = graph.slice(ff_out, (0, text_length, 0), (1, num_patches, d))
        hidden_states = _gated_residual(graph, hidden_states, gate_ff, ff_h)
        encoder_hidden_states = _gated_residual(graph, encoder_hidden_states, enc_gate_ff, ff_e)

    # 4. Final norm, AdaLayerNorm (chunk_dim=1 => shift then scale), output projection.
    hidden_states = graph.layer_norm(
        hidden_states,
        weights["norm_final.weight"],
        weights["norm_final.bias"],
        config.norm_eps,
    )
    out_mod = graph.linear(
        graph.silu(emb),
        weights["norm_out.linear.weight"],
        weights["norm_out.linear.bias"],
    )
    out_shift = graph.reshape(graph.slice(out_mod, (0, 0), (1, d)), (1, 1, d))
    out_scale = graph.reshape(graph.slice(out_mod, (0, d), (1, d)), (1, 1, d))
    hidden_states = _modulate(
        graph,
        hidden_states,
        weights["norm_out.norm.weight"],
        weights["norm_out.norm.bias"],
        out_scale,
        out_shift,
        config.norm_eps,
    )
    hidden_states = graph.linear(
        hidden_states,
        weights["proj_out.weight"],
        weights["proj_out.bias"],
    )

    # 5. Unpatchify [1, T*H_p*W_p, C*p*p] -> [1, T, C, H_lat, W_lat]
    output = graph.reshape(hidden_states, (1, latent_frames, h_p, w_p, config.out_channels, p, p))
    output = graph.transpose(output, (0, 1, 4, 2, 5, 3, 6))
    output = graph.reshape(output, (1, latent_frames, config.out_channels, latent_height, latent_width))
    output = graph.cast(output, trt.float32)
    output.name = "noise_pred"
    network.mark_output(output)
