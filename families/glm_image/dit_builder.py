# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""TensorRT engine for ``diffusers.GlmImageTransformer2DModel`` (DiT denoiser).

Matches ``diffusers==0.42.1`` ``GlmImageTransformer2DModel``:
- Image patch projector (2x2 patchify -> linear), glyph FeedForward (exact GELU),
  prior codebook embedding (zeroed BEFORE ``prior_projector`` when ``prior_token_drop == 1``)
  followed by ``prior_projector`` (linear -> SiLU -> linear).
- SDXL-style sinusoidal timestep + (crop_coords, target_size) condition embeddings -> SiLU.
- 30 transformer blocks with 12-way AdaLN-Zero, QK LayerNorm (no affine, eps=1e-5),
  2D split-half RoPE (``use_real_unbind_dim=-2``) on the image stream only, bidirectional
  joint attention over ``[glyph_tokens, image_tokens]``, and shared ``gelu-approximate`` FF.
- Final ``GlmImageAdaLayerNormContinuous`` (NO SiLU before linear) -> ``proj_out`` -> unpatchify.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import BinaryIO

import numpy as np
import tensorrt as trt

from . import trt_ops
from .config import DitConfig
from .trt_ops import DTYPES, FP32, Graph
from .weights import load_safetensors, take


def expected_dit_tensors(config: DitConfig) -> dict[str, tuple[int, ...]]:
    d = config.inner_dim
    patch_in = config.in_channels * config.patch_size * config.patch_size
    patch_out = config.out_channels * config.patch_size * config.patch_size
    t_dim = config.time_embed_dim
    cond_in = 4 * config.condition_dim
    expected: dict[str, tuple[int, ...]] = {
        "image_projector.proj.weight": (d, patch_in),
        "image_projector.proj.bias": (d,),
        "glyph_projector.net.0.proj.weight": (d, config.text_embed_dim),
        "glyph_projector.net.0.proj.bias": (d,),
        "glyph_projector.net.2.weight": (d, d),
        "glyph_projector.net.2.bias": (d,),
        "prior_token_embedding.weight": (config.prior_vq_quantizer_codebook_size, d),
        "prior_projector.net.0.proj.weight": (d, d),
        "prior_projector.net.0.proj.bias": (d,),
        "prior_projector.net.2.weight": (d, d),
        "prior_projector.net.2.bias": (d,),
        "time_condition_embed.timestep_embedder.linear_1.weight": (t_dim, t_dim),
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


def load_dit_weights(transformer_dir: Path, config: DitConfig) -> dict[str, np.ndarray]:
    return load_safetensors(transformer_dir, expected=expected_dit_tensors(config))


def compute_2d_rope(
    patch_h: int, patch_w: int, head_dim: int, theta: float = 10000.0
) -> tuple[np.ndarray, np.ndarray]:
    """Exact match for ``GlmImageRotaryPosEmbed`` returning FP32 ``(cos, sin)`` of shape ``[1, L, 1, head_dim]``."""
    dim_h = head_dim // 2
    dim_w = head_dim // 2
    h_inv = (1.0 / (theta ** (np.arange(0, dim_h, 2, dtype=np.float32) / float(dim_h)))).astype(
        np.float32
    )
    w_inv = (1.0 / (theta ** (np.arange(0, dim_w, 2, dtype=np.float32) / float(dim_w)))).astype(
        np.float32
    )
    h_seq = np.arange(patch_h, dtype=np.float32)
    w_seq = np.arange(patch_w, dtype=np.float32)
    freqs_h = np.outer(h_seq, h_inv)[:, None, :]
    freqs_w = np.outer(w_seq, w_inv)[None, :, :]
    freqs_h = np.broadcast_to(freqs_h, (patch_h, patch_w, dim_h // 2))
    freqs_w = np.broadcast_to(freqs_w, (patch_h, patch_w, dim_w // 2))
    freqs = np.concatenate([freqs_h, freqs_w], axis=-1)
    freqs = np.concatenate([freqs, freqs], axis=-1).reshape(1, patch_h * patch_w, 1, head_dim)
    return np.ascontiguousarray(np.cos(freqs), dtype=np.float32), np.ascontiguousarray(
        np.sin(freqs), dtype=np.float32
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
    graph: Graph, normed: trt.ITensor, scale: trt.ITensor, shift: trt.ITensor
) -> trt.ITensor:
    """``normed * (1 + scale) + shift`` with ``scale, shift`` shaped ``[1, 1, D]``."""
    return trt_ops.add(
        graph, trt_ops.mul(graph, normed, trt_ops.add_scalar(graph, scale, 1.0)), shift
    )


def _feed_forward(
    graph: Graph,
    tensor: trt.ITensor,
    w0: np.ndarray | trt.ITensor,
    b0: np.ndarray,
    w2: np.ndarray | trt.ITensor,
    b2: np.ndarray,
    s0: float | None = None,
    s2: float | None = None,
) -> trt.ITensor:
    """``Linear -> GELU(tanh) -> Linear``; a projection with an activation scale runs FP8."""
    h = (
        trt_ops.fp8_linear(graph, tensor, w0, b0, s0)
        if s0 is not None
        else trt_ops.linear(graph, tensor, w0, b0)
    )
    h = trt_ops.gelu_tanh(graph, h)
    if s2 is not None:
        return trt_ops.fp8_linear(graph, h, w2, b2, s2)
    return trt_ops.linear(graph, h, w2, b2)


def _projection(
    graph: Graph,
    tensor: trt.ITensor,
    weights: dict[str, np.ndarray],
    name: str,
    shape: tuple[int, int],
    fp8_scales: dict[str, float],
) -> trt.ITensor:
    """Linear ``name`` with bias; an FP8 GEMM when ``name`` has a calibrated activation scale."""
    weight = take(weights, f"{name}.weight", shape)
    bias = take(weights, f"{name}.bias", (shape[0],))
    if name in fp8_scales:
        return trt_ops.fp8_linear(graph, tensor, weight, bias, fp8_scales[name])
    return trt_ops.linear(graph, tensor, weight, bias)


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
    fp8_scales: dict[str, float],
) -> tuple[trt.ITensor, trt.ITensor]:
    p = f"transformer_blocks.{layer_idx}"
    d = config.inner_dim
    heads = config.num_attention_heads
    head_dim = config.attention_head_dim
    t_dim = config.time_embed_dim

    # 1. AdaLN-Zero (12 chunks)
    norm_h = trt_ops.layer_norm_no_affine(graph, hidden, 1e-5)
    norm_e = trt_ops.layer_norm_no_affine(graph, encoder_hidden, 1e-5)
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

    norm_h = _modulate(graph, norm_h, scale_msa, shift_msa)
    norm_e = _modulate(graph, norm_e, c_scale_msa, c_shift_msa)

    # 2. Joint attention: [encoder_hidden_states, hidden_states]
    joint = trt_ops.concat(graph, [norm_e, norm_h], 1)
    q = _projection(graph, joint, weights, f"{p}.attn1.to_q", (d, d), fp8_scales)
    k = _projection(graph, joint, weights, f"{p}.attn1.to_k", (d, d), fp8_scales)
    v = _projection(graph, joint, weights, f"{p}.attn1.to_v", (d, d), fp8_scales)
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
    attn_out = _projection(graph, attn_out, weights, f"{p}.attn1.to_out.0", (d, d), fp8_scales)
    attn_e, attn_h = _split_joint_axis1(graph, attn_out, text_len, image_len)
    hidden = trt_ops.add(graph, hidden, trt_ops.mul(graph, attn_h, gate_msa))
    encoder_hidden = trt_ops.add(graph, encoder_hidden, trt_ops.mul(graph, attn_e, c_gate_msa))

    # 3. Shared FeedForward on both streams
    ff_h_in = _modulate(
        graph, trt_ops.layer_norm_no_affine(graph, hidden, 1e-5), scale_mlp, shift_mlp
    )
    ff_e_in = _modulate(
        graph, trt_ops.layer_norm_no_affine(graph, encoder_hidden, 1e-5), c_scale_mlp, c_shift_mlp
    )
    w0 = take(weights, f"{p}.ff.net.0.proj.weight", (4 * d, d))
    b0 = take(weights, f"{p}.ff.net.0.proj.bias", (4 * d,))
    w2 = take(weights, f"{p}.ff.net.2.weight", (d, 4 * d))
    b2 = take(weights, f"{p}.ff.net.2.bias", (d,))
    # Both streams share the feed-forward: FP8 weights are quantized and stored once.
    s0 = fp8_scales.get(f"{p}.ff.net.0.proj")
    s2 = fp8_scales.get(f"{p}.ff.net.2")
    if s0 is not None:
        w0 = trt_ops.fp8_weight(graph, w0, len(ff_h_in.shape))
    if s2 is not None:
        w2 = trt_ops.fp8_weight(graph, w2, len(ff_h_in.shape))
    ff_h = _feed_forward(graph, ff_h_in, w0, b0, w2, b2, s0, s2)
    ff_e = _feed_forward(graph, ff_e_in, w0, b0, w2, b2, s0, s2)
    hidden = trt_ops.add(graph, hidden, trt_ops.mul(graph, ff_h, gate_mlp))
    encoder_hidden = trt_ops.add(graph, encoder_hidden, trt_ops.mul(graph, ff_e, c_gate_mlp))
    return hidden, encoder_hidden


def build_dit_plan(
    config: DitConfig,
    weights: dict[str, np.ndarray],
    destination: BinaryIO,
    *,
    precision: str,
    latent_height: int,
    latent_width: int,
    max_glyph_seq_len: int,
    verbose: bool,
    fp8_scales: dict[str, float] | None = None,
) -> None:
    """Build and stream the GLM-Image DiT denoiser engine to ``destination``.

    ``fp8_scales`` maps block projections to their calibrated activation scales; those run as
    FP8 GEMMs (``quantization="fp8"``). Without it the network is the BF16 / FP32 one.
    """
    fp8_scales = fp8_scales or {}
    compute = DTYPES[precision]
    p = config.patch_size
    patch_h = latent_height // p
    patch_w = latent_width // p
    image_len = patch_h * patch_w
    d = config.inner_dim
    t_dim = config.time_embed_dim
    cond_in = 4 * config.condition_dim

    graph = trt_ops.create_graph(verbose=verbose, compute=compute)

    latents = graph.network.add_input(
        "latents", FP32, (1, config.in_channels, latent_height, latent_width)
    )
    enc_in = graph.network.add_input("encoder_hidden_states", FP32, (1, -1, config.text_embed_dim))
    prior_id = graph.network.add_input("prior_token_id", trt.int32, (1, image_len))
    prior_drop = graph.network.add_input("prior_token_drop", trt.int32, (1,))
    timestep = graph.network.add_input("timestep", FP32, (1,))
    target_size = graph.network.add_input("target_size", FP32, (1, 2))
    crop_coords = graph.network.add_input("crop_coords", FP32, (1, 2))

    # 1. Image patchify + projection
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
        take(weights, "image_projector.proj.weight", (d, config.in_channels * p * p)),
        take(weights, "image_projector.proj.bias", (d,)),
    )

    # 2. Glyph projector: Linear -> exact GELU -> Linear
    enc = trt_ops.linear(
        graph,
        trt_ops.cast(graph, enc_in, compute),
        take(weights, "glyph_projector.net.0.proj.weight", (d, config.text_embed_dim)),
        take(weights, "glyph_projector.net.0.proj.bias", (d,)),
    )
    enc = trt_ops.gelu_erf(graph, enc)
    enc = trt_ops.linear(
        graph,
        enc,
        take(weights, "glyph_projector.net.2.weight", (d, d)),
        take(weights, "glyph_projector.net.2.bias", (d,)),
    )

    # 3. Prior token embedding -> drop mask BEFORE prior_projector (bias is non-zero!) -> linear-silu-linear
    prior_table = trt_ops.constant_compute(
        graph,
        take(weights, "prior_token_embedding.weight", (config.prior_vq_quantizer_codebook_size, d)),
    )
    prior_emb = trt_ops.gather(graph, prior_table, prior_id, 0)
    # keep_scale = 1.0 - float(prior_drop): 1 when drop=0, 0 when drop=1
    keep_fp32 = trt_ops.sub(
        graph,
        trt_ops.constant(graph, np.ones((1,), dtype=np.float32)),
        trt_ops.cast(graph, prior_drop, FP32),
    )
    keep_scale = trt_ops.reshape(graph, trt_ops.cast(graph, keep_fp32, compute), (1, 1, 1))
    prior_emb = trt_ops.mul(graph, prior_emb, keep_scale)
    prior_h = trt_ops.linear(
        graph,
        prior_emb,
        take(weights, "prior_projector.net.0.proj.weight", (d, d)),
        take(weights, "prior_projector.net.0.proj.bias", (d,)),
    )
    prior_h = trt_ops.silu(graph, prior_h)
    prior_h = trt_ops.linear(
        graph,
        prior_h,
        take(weights, "prior_projector.net.2.weight", (d, d)),
        take(weights, "prior_projector.net.2.bias", (d,)),
    )
    hidden = trt_ops.add(graph, hidden, prior_h)

    # 4. Combined timestep + SDXL condition embedding
    t_sin = trt_ops.cast(graph, _sinusoidal_embedding(graph, timestep, t_dim), compute)
    t_emb = trt_ops.linear(
        graph,
        t_sin,
        take(weights, "time_condition_embed.timestep_embedder.linear_1.weight", (t_dim, t_dim)),
        take(weights, "time_condition_embed.timestep_embedder.linear_1.bias", (t_dim,)),
    )
    t_emb = trt_ops.silu(graph, t_emb)
    t_emb = trt_ops.linear(
        graph,
        t_emb,
        take(weights, "time_condition_embed.timestep_embedder.linear_2.weight", (t_dim, t_dim)),
        take(weights, "time_condition_embed.timestep_embedder.linear_2.bias", (t_dim,)),
    )

    crop_sin = trt_ops.reshape(
        graph,
        _sinusoidal_embedding(
            graph, trt_ops.reshape(graph, crop_coords, (2,)), config.condition_dim
        ),
        (1, 2 * config.condition_dim),
    )
    size_sin = trt_ops.reshape(
        graph,
        _sinusoidal_embedding(
            graph, trt_ops.reshape(graph, target_size, (2,)), config.condition_dim
        ),
        (1, 2 * config.condition_dim),
    )
    cond_sin = trt_ops.cast(graph, trt_ops.concat(graph, [crop_sin, size_sin], 1), compute)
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
    temb = trt_ops.silu(graph, trt_ops.add(graph, t_emb, c_emb))

    # 5. Precomputed 2D RoPE + 30 transformer blocks
    cos_np, sin_np = compute_2d_rope(patch_h, patch_w, config.attention_head_dim)
    cos_t = trt_ops.constant(graph, cos_np)
    sin_t = trt_ops.constant(graph, sin_np)
    text_len = trt_ops.dim_size(graph, enc_in, 1)

    for layer_idx in range(config.num_layers):
        hidden, enc = _transformer_block(
            graph,
            hidden,
            enc,
            temb,
            cos_t,
            sin_t,
            text_len,
            image_len,
            layer_idx,
            weights,
            config,
            fp8_scales,
        )

    # 6. Final GlmImageAdaLayerNormContinuous (NO SiLU before linear!) -> proj_out -> unpatchify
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
    hidden = _modulate(
        graph, trt_ops.layer_norm_no_affine(graph, hidden, 1e-5), out_scale, out_shift
    )
    hidden = trt_ops.linear(
        graph,
        hidden,
        take(weights, "proj_out.weight", (config.out_channels * p * p, d)),
        take(weights, "proj_out.bias", (config.out_channels * p * p,)),
    )
    # Unpatchify: [1, Hp*Wp, C*p*p] -> [1, Hp, Wp, C, p, p] -> [1, C, Hp, p, Wp, p] -> [1, C, Hp*p, Wp*p]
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

    opt_t = min(64, max_glyph_seq_len)
    trt_ops.add_profile(
        graph,
        {
            "encoder_hidden_states": (
                (1, 1, config.text_embed_dim),
                (1, opt_t, config.text_embed_dim),
                (1, max_glyph_seq_len, config.text_embed_dim),
            ),
        },
    )
    if fp8_scales:
        # Keep per-layer names and precisions inspectable in quantized plans.
        graph.config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    trt_ops.write_plan(graph, "denoiser", destination)
