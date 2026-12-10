# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""TensorRT engine for ``diffusers.CogView4Transformer2DModel`` (DiT denoiser).

Matches ``diffusers==0.42.1`` ``CogView4Transformer2DModel``:
- ``CogView4PatchEmbed``: 2x2 patchify -> linear + single linear ``text_proj``.
- ``CogView3CombinedTimestepSizeEmbeddings``: sinusoidal ``timestep`` (width ``inner_dim``)
  and sinusoidal ``[original_size, crop_coords, target_size]`` (width ``6 * condition_dim``)
  -> 2-layer SiLU MLPs -> sum -> SiLU.
- ``num_layers`` joint text-image transformer blocks with 12-way AdaLN-Zero, QK LayerNorm
  (no affine, eps=1e-5), resolution-scaled 2D split-half RoPE (``use_real_unbind_dim=-2``)
  on image tokens only, bidirectional attention over ``[text, image]``, and shared
  ``gelu-approximate`` FeedForward.
- Final ``CogView4AdaLayerNormContinuous`` (no SiLU before linear) -> ``proj_out`` -> unpatchify.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import BinaryIO

import numpy as np
import tensorrt as trt

from . import trt_ops
from .config import DitConfig
from .positions import compute_2d_rope
from .trt_ops import DTYPES, FP32, Graph
from .weights import load_safetensors, take


def expected_dit_tensors(config: DitConfig) -> dict[str, tuple[int, ...]]:
    d = config.inner_dim
    patch_in = config.in_channels * config.patch_size * config.patch_size
    patch_out = config.out_channels * config.patch_size * config.patch_size
    t_dim = config.time_embed_dim
    cond_in = config.pooled_projection_dim
    expected: dict[str, tuple[int, ...]] = {
        "patch_embed.proj.weight": (d, patch_in),
        "patch_embed.proj.bias": (d,),
        "patch_embed.text_proj.weight": (d, config.text_embed_dim),
        "patch_embed.text_proj.bias": (d,),
        "time_condition_embed.timestep_embedder.linear_1.weight": (t_dim, d),
        "time_condition_embed.timestep_embedder.linear_1.bias": (t_dim,),
        "time_condition_embed.timestep_embedder.linear_2.weight": (t_dim, t_dim),
        "time_condition_embed.timestep_embedder.linear_2.bias": (t_dim,),
        "time_condition_embed.condition_embedder.linear_1.weight": (t_dim, cond_in),
        "time_condition_embed.condition_embedder.linear_1.bias": (t_dim,),
        "time_condition_embed.condition_embedder.linear_2.weight": (t_dim, t_dim),
        "time_condition_embed.condition_embedder.linear_2.bias": (t_dim,),
        "norm_out.linear.weight": (2 * d, t_dim),
        "norm_out.linear.bias": (2 * d,),
        "proj_out.weight": (patch_out, d),
        "proj_out.bias": (patch_out,),
    }
    for i in range(config.num_layers):
        p = f"transformer_blocks.{i}"
        expected[f"{p}.norm1.linear.weight"] = (12 * d, t_dim)
        expected[f"{p}.norm1.linear.bias"] = (12 * d,)
        for proj in ("to_q", "to_k", "to_v", "to_out.0"):
            expected[f"{p}.attn1.{proj}.weight"] = (d, d)
            expected[f"{p}.attn1.{proj}.bias"] = (d,)
        expected[f"{p}.ff.net.0.proj.weight"] = (4 * d, d)
        expected[f"{p}.ff.net.0.proj.bias"] = (4 * d,)
        expected[f"{p}.ff.net.2.weight"] = (d, 4 * d)
        expected[f"{p}.ff.net.2.bias"] = (d,)
    return expected


def load_dit_weights(
    transformer_dir: Path,
    config: DitConfig,
    *,
    root_dir: Path | None = None,
) -> dict[str, np.ndarray]:
    return load_safetensors(
        transformer_dir, expected=expected_dit_tensors(config), root_dir=root_dir
    )


def _sinusoidal_embedding(
    graph: Graph, x_1d: trt.ITensor, embedding_dim: int, max_period: float = 10000.0
) -> trt.ITensor:
    """``diffusers.models.embeddings.get_timestep_embedding`` with ``flip_sin_to_cos=True, downscale_freq_shift=0``."""
    half = embedding_dim // 2
    exponents = (-math.log(max_period) * np.arange(0, half, dtype=np.float32)) / float(half)
    freqs = np.exp(exponents).astype(np.float32).reshape(1, half)
    freqs_t = trt_ops.constant(graph, freqs)
    x_col = trt_ops.reshape(graph, trt_ops.cast(graph, x_1d, FP32), (-1, 1))
    angles = trt_ops.mul(graph, x_col, freqs_t)
    cos_v = graph.network.add_unary(angles, trt.UnaryOperation.COS).get_output(0)
    sin_v = graph.network.add_unary(angles, trt.UnaryOperation.SIN).get_output(0)
    return trt_ops.concat(graph, [cos_v, sin_v], 1)


def _apply_dit_rope_split_half(
    graph: Graph,
    image_qk: trt.ITensor,
    cos_t: trt.ITensor,
    sin_t: trt.ITensor,
    *,
    head_dim: int,
) -> trt.ITensor:
    """Apply split-half 2D RoPE (``use_real_unbind_dim=-2``) in FP32 to ``[1, L, heads, head_dim]``."""
    half = head_dim // 2
    wide = trt_ops.cast(graph, image_qk, FP32)
    x_real = trt_ops.gather(
        graph, wide, trt_ops.indices(graph, np.arange(0, half, dtype=np.int32)), 3
    )
    x_imag = trt_ops.gather(
        graph, wide, trt_ops.indices(graph, np.arange(half, head_dim, dtype=np.int32)), 3
    )
    neg_imag = graph.network.add_unary(x_imag, trt.UnaryOperation.NEG).get_output(0)
    x_rot = trt_ops.concat(graph, [neg_imag, x_real], 3)
    out = trt_ops.add(graph, trt_ops.mul(graph, wide, cos_t), trt_ops.mul(graph, x_rot, sin_t))
    return trt_ops.cast(graph, out, image_qk.dtype)


def _split_joint_axis1(
    graph: Graph,
    joint: trt.ITensor,
    text_len: trt.ITensor,
    image_len: int,
) -> tuple[trt.ITensor, trt.ITensor]:
    """Split ``joint`` of shape ``[1, T + L, ...]`` into ``([1, T, ...], [1, L, ...])`` with dynamic ``T``."""
    rank = len(joint.shape)
    zero = trt_ops.constant(graph, np.array([0], dtype=np.int64))
    one = trt_ops.constant(graph, np.array([1], dtype=np.int64))
    img_len_t = trt_ops.constant(graph, np.array([image_len], dtype=np.int64))
    tail_dims = [
        trt_ops.constant(graph, np.array([int(joint.shape[d])], dtype=np.int64))
        for d in range(2, rank)
    ]

    start_text = trt_ops.constant(graph, np.zeros((rank,), dtype=np.int64))
    size_text = trt_ops.concat(graph, [one, text_len, *tail_dims], 0)
    strides = (1,) * rank
    sl_text = graph.network.add_slice(joint, (0,) * rank, (1,) * rank, strides)
    sl_text.set_input(1, start_text)
    sl_text.set_input(2, size_text)

    start_img = trt_ops.concat(graph, [zero, text_len, *([zero] * (rank - 2))], 0)
    size_img = trt_ops.concat(graph, [one, img_len_t, *tail_dims], 0)
    sl_img = graph.network.add_slice(joint, (0,) * rank, (1,) * rank, strides)
    sl_img.set_input(1, start_img)
    sl_img.set_input(2, size_img)
    return sl_text.get_output(0), sl_img.get_output(0)


def _modulate(
    graph: Graph,
    tensor: trt.ITensor,
    scale: trt.ITensor,
    shift: trt.ITensor,
    *,
    eps: float = 1e-5,
) -> trt.ITensor:
    """Compute ``LayerNorm(tensor) * (1 + scale) + shift`` in FP32 to preserve small ``scale``."""
    norm_fp32 = trt_ops.layer_norm_no_affine_fp32(graph, tensor, eps)
    scale_fp32 = trt_ops.cast(graph, scale, FP32)
    shift_fp32 = trt_ops.cast(graph, shift, FP32)
    gain = trt_ops.add_scalar(graph, scale_fp32, 1.0)
    out_fp32 = trt_ops.add(graph, trt_ops.mul(graph, norm_fp32, gain), shift_fp32)
    return trt_ops.cast(graph, out_fp32, tensor.dtype)


def _feed_forward(
    graph: Graph,
    tensor: trt.ITensor,
    rhs0: trt.ITensor,
    bias0: trt.ITensor | None,
    rhs2: trt.ITensor,
    bias2: trt.ITensor | None,
) -> trt.ITensor:
    h = trt_ops.linear_prepared(graph, tensor, rhs0, bias0)
    h = trt_ops.gelu_tanh(graph, h)
    return trt_ops.linear_prepared(graph, h, rhs2, bias2)


def _transformer_block(
    graph: Graph,
    hidden: trt.ITensor,
    encoder_hidden: trt.ITensor,
    temb: trt.ITensor,
    cos_t: trt.ITensor,
    sin_t: trt.ITensor,
    text_len: trt.ITensor,
    image_len: int,
    layer_idx: int,
    weights: dict[str, np.ndarray],
    config: DitConfig,
) -> tuple[trt.ITensor, trt.ITensor]:
    p = f"transformer_blocks.{layer_idx}"
    d = config.inner_dim
    heads = config.num_attention_heads
    head_dim = config.attention_head_dim
    t_dim = config.time_embed_dim

    # 1. AdaLN-Zero (12 chunks)
    emb = trt_ops.linear(
        graph,
        temb,
        take(weights, f"{p}.norm1.linear.weight", (12 * d, t_dim)),
        take(weights, f"{p}.norm1.linear.bias", (12 * d,)),
    )
    chunks = [
        trt_ops.reshape(graph, trt_ops.slice_static(graph, emb, (0, idx * d), (1, d)), (1, 1, d))
        for idx in range(12)
    ]
    (
        shift_msa,
        c_shift_msa,
        scale_msa,
        c_scale_msa,
        gate_msa,
        c_gate_msa,
        shift_mlp,
        c_shift_mlp,
        scale_mlp,
        c_scale_mlp,
        gate_mlp,
        c_gate_mlp,
    ) = chunks

    norm_h = _modulate(graph, hidden, scale_msa, shift_msa)
    norm_e = _modulate(graph, encoder_hidden, c_scale_msa, c_shift_msa)

    # 2. Joint attention: [encoder_hidden_states, hidden_states]
    joint = trt_ops.concat(graph, [norm_e, norm_h], 1)
    q = trt_ops.linear(
        graph,
        joint,
        take(weights, f"{p}.attn1.to_q.weight", (d, d)),
        take(weights, f"{p}.attn1.to_q.bias", (d,)),
    )
    k = trt_ops.linear(
        graph,
        joint,
        take(weights, f"{p}.attn1.to_k.weight", (d, d)),
        take(weights, f"{p}.attn1.to_k.bias", (d,)),
    )
    v = trt_ops.linear(
        graph,
        joint,
        take(weights, f"{p}.attn1.to_v.weight", (d, d)),
        take(weights, f"{p}.attn1.to_v.bias", (d,)),
    )
    q = trt_ops.reshape(graph, q, (1, -1, heads, head_dim))
    k = trt_ops.reshape(graph, k, (1, -1, heads, head_dim))
    v = trt_ops.reshape(graph, v, (1, -1, heads, head_dim))

    q = trt_ops.layer_norm_no_affine(graph, q, 1e-5)
    k = trt_ops.layer_norm_no_affine(graph, k, 1e-5)

    # 2D RoPE on image tokens only
    q_txt, q_img = _split_joint_axis1(graph, q, text_len, image_len)
    k_txt, k_img = _split_joint_axis1(graph, k, text_len, image_len)
    q_img = _apply_dit_rope_split_half(graph, q_img, cos_t, sin_t, head_dim=head_dim)
    k_img = _apply_dit_rope_split_half(graph, k_img, cos_t, sin_t, head_dim=head_dim)
    q = trt_ops.transpose(graph, trt_ops.concat(graph, [q_txt, q_img], 1), (0, 2, 1, 3))
    k = trt_ops.transpose(graph, trt_ops.concat(graph, [k_txt, k_img], 1), (0, 2, 1, 3))
    v = trt_ops.transpose(graph, v, (0, 2, 1, 3))

    attn_out = trt_ops.attention(graph, q, k, v, causal=False)
    attn_out = trt_ops.reshape(graph, attn_out, (1, -1, d), first_transpose=(0, 2, 1, 3))
    attn_out = trt_ops.linear(
        graph,
        attn_out,
        take(weights, f"{p}.attn1.to_out.0.weight", (d, d)),
        take(weights, f"{p}.attn1.to_out.0.bias", (d,)),
    )
    attn_e, attn_h = _split_joint_axis1(graph, attn_out, text_len, image_len)
    hidden = trt_ops.gated_residual_add(graph, hidden, attn_h, gate_msa)
    encoder_hidden = trt_ops.gated_residual_add(graph, encoder_hidden, attn_e, c_gate_msa)

    # 3. Shared FeedForward on both streams (instantiate projection constants once per block)
    ff_h_in = _modulate(graph, hidden, scale_mlp, shift_mlp)
    ff_e_in = _modulate(graph, encoder_hidden, c_scale_mlp, c_shift_mlp)
    rhs0, bias0 = trt_ops.prepare_linear_constants(
        graph,
        len(ff_h_in.shape),
        take(weights, f"{p}.ff.net.0.proj.weight", (4 * d, d)),
        take(weights, f"{p}.ff.net.0.proj.bias", (4 * d,)),
    )
    rhs2, bias2 = trt_ops.prepare_linear_constants(
        graph,
        len(ff_h_in.shape),
        take(weights, f"{p}.ff.net.2.weight", (d, 4 * d)),
        take(weights, f"{p}.ff.net.2.bias", (d,)),
    )
    ff_h = _feed_forward(graph, ff_h_in, rhs0, bias0, rhs2, bias2)
    ff_e = _feed_forward(graph, ff_e_in, rhs0, bias0, rhs2, bias2)
    hidden = trt_ops.gated_residual_add(graph, hidden, ff_h, gate_mlp)
    encoder_hidden = trt_ops.gated_residual_add(graph, encoder_hidden, ff_e, c_gate_mlp)
    return hidden, encoder_hidden


def build_dit_plan(
    config: DitConfig,
    weights: dict[str, np.ndarray],
    destination: BinaryIO,
    *,
    precision: str,
    latent_height: int,
    latent_width: int,
    max_text_seq_len: int,
    verbose: bool,
) -> None:
    """Build and stream the CogView4 DiT denoiser engine to ``destination``."""
    compute = DTYPES[precision]
    p = config.patch_size
    patch_h = latent_height // p
    patch_w = latent_width // p
    image_len = patch_h * patch_w
    d = config.inner_dim
    t_dim = config.time_embed_dim
    cond_in = config.pooled_projection_dim

    graph = trt_ops.create_graph(verbose=verbose, compute=compute)

    latents = graph.network.add_input(
        "latents", FP32, (1, config.in_channels, latent_height, latent_width)
    )
    enc_in = graph.network.add_input("encoder_hidden_states", FP32, (1, -1, config.text_embed_dim))
    timestep = graph.network.add_input("timestep", FP32, (1,))
    original_size = graph.network.add_input("original_size", FP32, (1, 2))
    target_size = graph.network.add_input("target_size", FP32, (1, 2))
    crop_coords = graph.network.add_input("crop_coords", FP32, (1, 2))

    opt_text = min(max_text_seq_len, max(16, min(128, max_text_seq_len)))
    trt_ops.add_profile(
        graph,
        {
            "encoder_hidden_states": (
                (1, 1, config.text_embed_dim),
                (1, opt_text, config.text_embed_dim),
                (1, max_text_seq_len, config.text_embed_dim),
            )
        },
    )

    # 1. Image patchify + text linear projection (CogView4PatchEmbed)
    patched = trt_ops.reshape(
        graph,
        trt_ops.cast(graph, latents, compute),
        (1, config.in_channels, patch_h, p, patch_w, p),
    )
    patched = trt_ops.reshape(
        graph,
        patched,
        (1, image_len, config.in_channels * p * p),
        first_transpose=(0, 2, 4, 1, 3, 5),
    )
    hidden = trt_ops.linear(
        graph,
        patched,
        take(weights, "patch_embed.proj.weight", (d, config.in_channels * p * p)),
        take(weights, "patch_embed.proj.bias", (d,)),
    )
    enc = trt_ops.linear(
        graph,
        trt_ops.cast(graph, enc_in, compute),
        take(weights, "patch_embed.text_proj.weight", (d, config.text_embed_dim)),
        take(weights, "patch_embed.text_proj.bias", (d,)),
    )

    # 2. CogView3CombinedTimestepSizeEmbeddings -> SiLU
    t_sin = trt_ops.cast(graph, _sinusoidal_embedding(graph, timestep, d), compute)
    t_emb = trt_ops.linear(
        graph,
        t_sin,
        take(weights, "time_condition_embed.timestep_embedder.linear_1.weight", (t_dim, d)),
        take(weights, "time_condition_embed.timestep_embedder.linear_1.bias", (t_dim,)),
    )
    t_emb = trt_ops.silu(graph, t_emb)
    t_emb = trt_ops.linear(
        graph,
        t_emb,
        take(weights, "time_condition_embed.timestep_embedder.linear_2.weight", (t_dim, t_dim)),
        take(weights, "time_condition_embed.timestep_embedder.linear_2.bias", (t_dim,)),
    )

    # CogView4Pipeline creates original_size, target_size, and crop_coords in transformer.dtype
    # (BF16 in BF16 mode) before get_timestep_embedding widens to FP32.
    orig_rounded = trt_ops.cast(graph, original_size, compute)
    crop_rounded = trt_ops.cast(graph, crop_coords, compute)
    targ_rounded = trt_ops.cast(graph, target_size, compute)
    orig_sin = trt_ops.reshape(
        graph,
        _sinusoidal_embedding(
            graph, trt_ops.reshape(graph, orig_rounded, (2,)), config.condition_dim
        ),
        (1, 2 * config.condition_dim),
    )
    crop_sin = trt_ops.reshape(
        graph,
        _sinusoidal_embedding(
            graph, trt_ops.reshape(graph, crop_rounded, (2,)), config.condition_dim
        ),
        (1, 2 * config.condition_dim),
    )
    targ_sin = trt_ops.reshape(
        graph,
        _sinusoidal_embedding(
            graph, trt_ops.reshape(graph, targ_rounded, (2,)), config.condition_dim
        ),
        (1, 2 * config.condition_dim),
    )
    # Exact CogView3CombinedTimestepSizeEmbeddings order: [original_size, crop_coords, target_size]
    cond_sin = trt_ops.cast(
        graph, trt_ops.concat(graph, [orig_sin, crop_sin, targ_sin], 1), compute
    )
    c_emb = trt_ops.linear(
        graph,
        cond_sin,
        take(weights, "time_condition_embed.condition_embedder.linear_1.weight", (t_dim, cond_in)),
        take(weights, "time_condition_embed.condition_embedder.linear_1.bias", (t_dim,)),
    )
    c_emb = trt_ops.silu(graph, c_emb)
    c_emb = trt_ops.linear(
        graph,
        c_emb,
        take(weights, "time_condition_embed.condition_embedder.linear_2.weight", (t_dim, t_dim)),
        take(weights, "time_condition_embed.condition_embedder.linear_2.bias", (t_dim,)),
    )
    temb = trt_ops.silu(graph, trt_ops.residual_add(graph, t_emb, c_emb))

    # 3. Precomputed 2D RoPE + transformer blocks
    cos_np, sin_np = compute_2d_rope(
        patch_h, patch_w, config.attention_head_dim, config.rope_axes_dim
    )
    cos_t = trt_ops.constant(graph, cos_np)
    sin_t = trt_ops.constant(graph, sin_np)
    text_len = trt_ops.dim_size(graph, enc_in, 1)

    for layer_idx in range(config.num_layers):
        hidden, enc = _transformer_block(
            graph, hidden, enc, temb, cos_t, sin_t, text_len, image_len, layer_idx, weights, config
        )

    # 4. Final CogView4AdaLayerNormContinuous (NO SiLU before linear!) -> proj_out -> unpatchify
    out_mod = trt_ops.linear(
        graph,
        temb,
        take(weights, "norm_out.linear.weight", (2 * d, t_dim)),
        take(weights, "norm_out.linear.bias", (2 * d,)),
    )
    out_scale = trt_ops.reshape(
        graph, trt_ops.slice_static(graph, out_mod, (0, 0), (1, d)), (1, 1, d)
    )
    out_shift = trt_ops.reshape(
        graph, trt_ops.slice_static(graph, out_mod, (0, d), (1, d)), (1, 1, d)
    )
    hidden = _modulate(graph, hidden, out_scale, out_shift)
    hidden = trt_ops.linear(
        graph,
        hidden,
        take(weights, "proj_out.weight", (config.out_channels * p * p, d)),
        take(weights, "proj_out.bias", (config.out_channels * p * p,)),
    )
    unpatched = trt_ops.reshape(graph, hidden, (1, patch_h, patch_w, config.out_channels, p, p))
    unpatched = trt_ops.reshape(
        graph,
        unpatched,
        (1, config.out_channels, latent_height, latent_width),
        first_transpose=(0, 3, 1, 4, 2, 5),
    )
    velocity = trt_ops.cast(graph, unpatched, FP32)
    velocity.name = "velocity"
    graph.network.mark_output(velocity)
    trt_ops.write_plan(graph, "denoiser", destination)
