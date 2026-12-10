# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Kandinsky6Transformer3DModel TensorRT builders for joint video/audio denoising."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from .checkpoint import TransformerConfig

if TYPE_CHECKING:
    import tensorrt as trt

    from .graph import Graph

_F32_RMS_EPS = float(np.finfo(np.float32).eps)


def dit_chunk_ranges(num_blocks: int, max_blocks_per_chunk: int = 8) -> list[tuple[int, int]]:
    return [
        (start, min(start + max_blocks_per_chunk, num_blocks))
        for start in range(0, num_blocks, max_blocks_per_chunk)
    ]


def _get_freqs(dim: int, max_period: float = 10000.0) -> np.ndarray:
    return np.exp(
        -math.log(max_period) * np.arange(0, dim, dtype=np.float32) / np.float32(dim)
    ).astype(np.float32)


def rope_1d_tables(
    length: int, head_dim: int, *, freqs_scaling: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    freq = (_get_freqs(head_dim // 2) * np.float32(freqs_scaling)).astype(np.float32)
    angles = np.outer(np.arange(length, dtype=np.float32), freq).astype(np.float32)
    angles = angles.reshape(1, length, 1, head_dim // 2)
    return np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)


def _apply_scale_shift(
    g: Graph, normed_f32: trt.ITensor, x_orig: trt.ITensor, scale: trt.ITensor, shift: trt.ITensor
) -> trt.ITensor:
    trt = g.trt
    bshape = (1,) + (1,) * (len(x_orig.shape) - 2) + (int(x_orig.shape[-1]),)
    sc = g.reshape(g.cast(scale, trt.float32), bshape)
    sh = g.reshape(g.cast(shift, trt.float32), bshape)
    one_plus = g.add(sc, 1.0, out_dtype=trt.float32)
    affine = g.add(g.mul(normed_f32, one_plus, out_dtype=trt.float32), sh, out_dtype=trt.float32)
    return g.cast(affine, x_orig.dtype)


def _apply_gate_sum(g: Graph, x: trt.ITensor, out: trt.ITensor, gate: trt.ITensor) -> trt.ITensor:
    trt = g.trt
    bshape = (1,) + (1,) * (len(x.shape) - 2) + (int(x.shape[-1]),)
    gt = g.reshape(g.cast(gate, trt.float32), bshape)
    gated = g.mul(gt, out, out_dtype=trt.float32)
    return g.add(x, gated, out_dtype=x.dtype)


def _modulation(g: Graph, time_embed: trt.ITensor, prefix: str) -> trt.ITensor:
    """AdaLN modulation evaluated in FP32 to avoid BF16 scale/shift rounding drift."""
    trt = g.trt
    act = g.silu(g.cast(time_embed, trt.float32), out_dtype=trt.float32)
    return g.linear(act, f"{prefix}.out_layer", compute_dtype=trt.float32)


def _k6_attention(
    g: Graph,
    hidden: trt.ITensor,
    prefix: str,
    num_heads: int,
    head_dim: int,
    *,
    encoder_hidden: trt.ITensor | None = None,
    rope_q: tuple[trt.ITensor, trt.ITensor] | None = None,
    rope_kv: tuple[trt.ITensor, trt.ITensor] | None = None,
    attn_mask: trt.ITensor | None = None,
    explicit_fp32: bool = False,
) -> trt.ITensor:
    trt = g.trt
    kv_src = hidden if encoder_hidden is None else encoder_hidden
    q = g.reshape(
        g.linear(hidden, f"{prefix}.to_query", compute_dtype=trt.bfloat16),
        (1, -1, num_heads, head_dim),
    )
    k = g.reshape(
        g.linear(kv_src, f"{prefix}.to_key", compute_dtype=trt.bfloat16),
        (1, -1, num_heads, head_dim),
    )
    v = g.reshape(
        g.linear(kv_src, f"{prefix}.to_value", compute_dtype=trt.bfloat16),
        (1, -1, num_heads, head_dim),
    )
    q = g.rms_norm(q, f"{prefix}.query_norm.weight", _F32_RMS_EPS, out_dtype=trt.bfloat16)
    k = g.rms_norm(k, f"{prefix}.key_norm.weight", _F32_RMS_EPS, out_dtype=trt.bfloat16)
    if rope_q is not None:
        q = g.rope_interleaved_2x2(q, rope_q[0], rope_q[1])
    if rope_kv is not None:
        k = g.rope_interleaved_2x2(k, rope_kv[0], rope_kv[1])
    if attn_mask is not None or explicit_fp32 or head_dim > 128:
        # Masked text attentions and short-sequence audio/cross-modal attentions run explicit
        # FP32 matmul-softmax-matmul so non-tile-aligned lengths never decompose to BF16 softmax.
        ctx_bhsd = g.sdpa_explicit_fp32(
            g.transpose(q, (0, 2, 1, 3)),
            g.transpose(k, (0, 2, 1, 3)),
            g.transpose(v, (0, 2, 1, 3)),
            mask=attn_mask,
            out_dtype=trt.bfloat16,
        )
        ctx = g.transpose(ctx_bhsd, (0, 2, 1, 3))
    else:
        ctx = g.sdpa_fused(q, k, v, mask=None, is_causal=False, out_dtype=trt.bfloat16)
    flat = g.reshape(ctx, (1, -1, num_heads * head_dim))
    return g.linear(flat, f"{prefix}.out_layer", compute_dtype=trt.bfloat16)


def _k6_feed_forward(g: Graph, hidden: trt.ITensor, prefix: str) -> trt.ITensor:
    trt = g.trt
    proj = g.linear(hidden, f"{prefix}.net.0.proj", compute_dtype=trt.bfloat16, bias=False)
    act = g.gelu_exact(proj, out_dtype=trt.bfloat16)
    return g.linear(act, f"{prefix}.net.2", compute_dtype=trt.bfloat16, bias=False)


def _sinusoidal_time_embedding(
    g: Graph, timestep: trt.ITensor, model_dim: int, prefix: str
) -> trt.ITensor:
    trt = g.trt
    half = model_dim // 2
    freqs = _get_freqs(half, 10000.0).reshape(1, half)
    args = g.mul(
        g.reshape(g.cast(timestep, trt.float32), (1, 1)),
        g.const(freqs, trt.float32),
        out_dtype=trt.float32,
    )
    cos_t = g.net.add_unary(args, trt.UnaryOperation.COS).get_output(0)
    sin_t = g.net.add_unary(args, trt.UnaryOperation.SIN).get_output(0)
    # flip_sin_to_cos=True -> [cos, sin]
    emb = g.concat([cos_t, sin_t], axis=1)
    h1 = g.linear(emb, f"{prefix}.timestep_embedder.linear_1", compute_dtype=trt.float32)
    h1 = g.silu(h1, out_dtype=trt.float32)
    return g.linear(h1, f"{prefix}.timestep_embedder.linear_2", compute_dtype=trt.float32)


def populate_dit_text(g: Graph, cfg: TransformerConfig, seq_len: int) -> None:
    """Timestep embeddings + pooled CLIP embeddings + 2-layer video/audio text encoder branches."""
    trt = g.trt
    enc_hidden = g.add_input("encoder_hidden_states", trt.bfloat16, (1, seq_len, cfg.in_text_dim))
    pooled = g.add_input("pooled_projections", trt.bfloat16, (1, cfg.in_text_dim2))
    timestep = g.add_input("timestep", trt.float32, (1,))
    text_mask = g.add_input("text_attn_mask", trt.float32, (1, 1, 1, seq_len))

    for branch, md, td, nh, hd in (
        ("video", cfg.model_dim, cfg.time_dim, cfg.num_heads, cfg.head_dim),
        ("audio", cfg.model_dim_a, cfg.time_dim_a, cfg.num_heads_a, cfg.head_dim_a),
    ):
        cos_np, sin_np = rope_1d_tables(seq_len, hd)
        rope = (g.const(cos_np, trt.float32), g.const(sin_np, trt.float32))
        txt_lin = g.linear(
            enc_hidden, f"{branch}_text_embeddings.in_layer", compute_dtype=trt.bfloat16
        )
        txt = g.layer_norm(
            txt_lin, f"{branch}_text_embeddings.norm", 1e-5, affine=True, out_dtype=trt.bfloat16
        )

        t_sin = _sinusoidal_time_embedding(g, timestep, md, f"{branch}_time_embeddings")
        pool_lin = g.linear(
            pooled, f"{branch}_pooled_text_embeddings.in_layer", compute_dtype=trt.bfloat16
        )
        pool_emb = g.layer_norm(
            pool_lin,
            f"{branch}_pooled_text_embeddings.norm",
            1e-5,
            affine=True,
            out_dtype=trt.bfloat16,
        )
        temb = g.add(t_sin, pool_emb, out_dtype=trt.float32)

        for idx in range(cfg.num_text_blocks):
            bp = f"{branch}_text_transformer_blocks.{idx}"
            mod = _modulation(g, temb, f"{bp}.text_modulation")  # [1, 6 * md]
            sa_sh = g.slice_channels(mod, 0, md)
            sa_sc = g.slice_channels(mod, md, md)
            sa_gt = g.slice_channels(mod, 2 * md, md)
            ff_sh = g.slice_channels(mod, 3 * md, md)
            ff_sc = g.slice_channels(mod, 4 * md, md)
            ff_gt = g.slice_channels(mod, 5 * md, md)

            norm1 = g.layer_norm(txt, None, 1e-5, affine=False, out_dtype=trt.float32)
            sa_in = _apply_scale_shift(g, norm1, txt, sa_sc, sa_sh)
            sa_out = _k6_attention(
                g, sa_in, f"{bp}.attn", nh, hd, rope_q=rope, rope_kv=rope, attn_mask=text_mask
            )
            txt = _apply_gate_sum(g, txt, sa_out, sa_gt)

            norm2 = g.layer_norm(txt, None, 1e-5, affine=False, out_dtype=trt.float32)
            ff_in = _apply_scale_shift(g, norm2, txt, ff_sc, ff_sh)
            ff_out = _k6_feed_forward(g, ff_in, f"{bp}.feed_forward")
            txt = _apply_gate_sum(g, txt, ff_out, ff_gt)

        g.mark_output(txt, f"{branch}_text_embed", trt.bfloat16)
        g.mark_output(temb, f"{branch}_temb", trt.float32)


def populate_dit_input(
    g: Graph,
    cfg: TransformerConfig,
    min_latent_frames: int,
    max_latent_frames: int,
    latent_height: int,
    latent_width: int,
    audio_length: int,
) -> None:
    """Patchify visual latents (+ token type embeddings) and project audio latents."""
    trt = g.trt
    assert g.store is not None
    pt, ph, pw = cfg.patch_size
    c_in = cfg.visual_input_channels
    hp = latent_height // ph
    wp = latent_width // pw

    # Pre-packed patchified visual input from host/GPU: [1, -1 (T_vis * hp * wp), pt * ph * pw * c_in]
    # plus per-token type IDs [1, -1 (T_vis * hp * wp)].
    min_tokens = min_latent_frames * hp * wp
    max_tokens = max_latent_frames * hp * wp
    patch_dim = pt * ph * pw * c_in

    vis_patches = g.add_input(
        "visual_patches",
        trt.bfloat16,
        (1, -1, patch_dim),
        bounds=((1, min_tokens, patch_dim), (1, min_tokens, patch_dim), (1, max_tokens, patch_dim)),
    )
    vis_type_ids = g.add_input(
        "visual_token_type_ids",
        trt.int32,
        (1, -1),
        bounds=((1, min_tokens), (1, min_tokens), (1, max_tokens)),
    )
    aud_in = g.add_input("audio_hidden_states", trt.bfloat16, (1, audio_length, cfg.in_audio_dim))

    vis_emb = g.linear(vis_patches, "visual_embeddings.in_layer", compute_dtype=trt.bfloat16)
    raw_type_table = g.store.read_f32("visual_token_type_embeddings.weight")
    # Row 2 is a zero vector representing `visual_token_type_ids=None` in unconditioned T2AV mode,
    # whereas I2AV mode uses row 0 on generated frames and row 1 on the conditioned tail frame.
    padded_type_table = np.vstack(
        [raw_type_table, np.zeros((1, raw_type_table.shape[1]), dtype=np.float32)]
    )
    type_table = g.const(padded_type_table, trt.bfloat16)
    type_emb = g.gather(type_table, vis_type_ids, axis=0)
    vis_emb = g.add(vis_emb, type_emb, out_dtype=trt.bfloat16)

    aud_lin = g.linear(aud_in, "audio_embeddings.in_layer", compute_dtype=trt.bfloat16)
    aud_emb = g.layer_norm(
        aud_lin, "audio_embeddings.norm", 1e-5, affine=True, out_dtype=trt.bfloat16
    )

    g.mark_output(vis_emb, "visual_embed", trt.bfloat16)
    g.mark_output(aud_emb, "audio_embed", trt.bfloat16)


def populate_dit_block_chunk(
    g: Graph,
    cfg: TransformerConfig,
    block_start: int,
    block_end: int,
    min_vis_tokens: int,
    max_vis_tokens: int,
    audio_length: int,
    text_seq_len: int,
) -> None:
    """Fused cross-modal video/audio decoder blocks `[block_start, block_end)`."""
    trt = g.trt
    md = cfg.model_dim
    mda = cfg.model_dim_a
    hd = cfg.head_dim
    hda = cfg.head_dim_a

    vis = g.add_input(
        "visual_embed",
        trt.bfloat16,
        (1, -1, md),
        bounds=((1, min_vis_tokens, md), (1, min_vis_tokens, md), (1, max_vis_tokens, md)),
    )
    aud = g.add_input("audio_embed", trt.bfloat16, (1, audio_length, mda))
    text_v = g.add_input("video_text_embed", trt.bfloat16, (1, text_seq_len, md))
    text_a = g.add_input("audio_text_embed", trt.bfloat16, (1, text_seq_len, mda))
    t_v = g.add_input("video_temb", trt.float32, (1, cfg.time_dim))
    t_a = g.add_input("audio_temb", trt.float32, (1, cfg.time_dim_a))
    vis_cos = g.add_input(
        "vis_cos",
        trt.float32,
        (1, -1, 1, hd // 2),
        bounds=(
            (1, min_vis_tokens, 1, hd // 2),
            (1, min_vis_tokens, 1, hd // 2),
            (1, max_vis_tokens, 1, hd // 2),
        ),
    )
    vis_sin = g.add_input(
        "vis_sin",
        trt.float32,
        (1, -1, 1, hd // 2),
        bounds=(
            (1, min_vis_tokens, 1, hd // 2),
            (1, min_vis_tokens, 1, hd // 2),
            (1, max_vis_tokens, 1, hd // 2),
        ),
    )
    text_mask = g.add_input("text_attn_mask", trt.float32, (1, 1, 1, text_seq_len))

    vis_rope = (vis_cos, vis_sin)
    aud_cos_np, aud_sin_np = rope_1d_tables(
        audio_length, hda, freqs_scaling=cfg.audio_freqs_scaling
    )
    aud_rope = (g.const(aud_cos_np, trt.float32), g.const(aud_sin_np, trt.float32))

    for blk_idx in range(block_start, block_end):
        bp = f"visual_transformer_blocks.{blk_idx}"

        # 1. Video self-attention + pre-cross-attention
        v_mod = _modulation(g, t_v, f"{bp}.video_dec_block.visual_modulation")  # [1, 9 * md]
        v_sa_sh = g.slice_channels(v_mod, 0, md)
        v_sa_sc = g.slice_channels(v_mod, md, md)
        v_sa_gt = g.slice_channels(v_mod, 2 * md, md)
        v_ca_sh = g.slice_channels(v_mod, 3 * md, md)
        v_ca_sc = g.slice_channels(v_mod, 4 * md, md)
        v_ca_gt = g.slice_channels(v_mod, 5 * md, md)
        v_ff_sh = g.slice_channels(v_mod, 6 * md, md)
        v_ff_sc = g.slice_channels(v_mod, 7 * md, md)
        v_ff_gt = g.slice_channels(v_mod, 8 * md, md)

        v_sa_in = _apply_scale_shift(
            g,
            g.layer_norm(vis, None, 1e-5, affine=False, out_dtype=trt.float32),
            vis,
            v_sa_sc,
            v_sa_sh,
        )
        v_sa_out = _k6_attention(
            g,
            v_sa_in,
            f"{bp}.video_dec_block.self_attention",
            cfg.num_heads,
            hd,
            rope_q=vis_rope,
            rope_kv=vis_rope,
        )
        vis = _apply_gate_sum(g, vis, v_sa_out, v_sa_gt)
        vis_pre_ca = _apply_scale_shift(
            g,
            g.layer_norm(vis, None, 1e-5, affine=False, out_dtype=trt.float32),
            vis,
            v_ca_sc,
            v_ca_sh,
        )
        vis_out_t = _k6_attention(
            g,
            vis_pre_ca,
            f"{bp}.video_dec_block.cross_attention",
            cfg.num_heads,
            hd,
            encoder_hidden=text_v,
            attn_mask=text_mask,
        )

        # 2. Audio self-attention + text cross-attention
        a_mod = _modulation(g, t_a, f"{bp}.audio_dec_block.visual_modulation")  # [1, 9 * mda]
        a_sa_sh = g.slice_channels(a_mod, 0, mda)
        a_sa_sc = g.slice_channels(a_mod, mda, mda)
        a_sa_gt = g.slice_channels(a_mod, 2 * mda, mda)
        a_ca_sh = g.slice_channels(a_mod, 3 * mda, mda)
        a_ca_sc = g.slice_channels(a_mod, 4 * mda, mda)
        a_ca_gt = g.slice_channels(a_mod, 5 * mda, mda)
        a_ff_sh = g.slice_channels(a_mod, 6 * mda, mda)
        a_ff_sc = g.slice_channels(a_mod, 7 * mda, mda)
        a_ff_gt = g.slice_channels(a_mod, 8 * mda, mda)

        a_sa_in = _apply_scale_shift(
            g,
            g.layer_norm(aud, None, 1e-5, affine=False, out_dtype=trt.float32),
            aud,
            a_sa_sc,
            a_sa_sh,
        )
        a_sa_out = _k6_attention(
            g,
            a_sa_in,
            f"{bp}.audio_dec_block.self_attention",
            cfg.num_heads_a,
            hda,
            rope_q=aud_rope,
            rope_kv=aud_rope,
        )
        aud = _apply_gate_sum(g, aud, a_sa_out, a_sa_gt)
        aud_pre_ca = _apply_scale_shift(
            g,
            g.layer_norm(aud, None, 1e-5, affine=False, out_dtype=trt.float32),
            aud,
            a_ca_sc,
            a_ca_sh,
        )
        aud_out_t = _k6_attention(
            g,
            aud_pre_ca,
            f"{bp}.audio_dec_block.cross_attention",
            cfg.num_heads_a,
            hda,
            encoder_hidden=text_a,
            attn_mask=text_mask,
        )
        aud = _apply_gate_sum(g, aud, aud_out_t, a_ca_gt)

        # 3. Bidirectional Video <-> Audio cross-attention
        t_va_mod = t_v if cfg.fix_modulation else t_a
        t_av_mod = t_a if cfg.fix_modulation else t_v
        va_params = _modulation(g, t_va_mod, f"{bp}.va_modulation")
        av_params = _modulation(g, t_av_mod, f"{bp}.av_modulation")
        if cfg.cross_gates:
            va_shift = g.slice_channels(va_params, 0, md)
            va_scale = g.slice_channels(va_params, md, md)
            va_gate = g.slice_channels(va_params, 2 * md, mda)
            av_shift = g.slice_channels(av_params, 0, mda)
            av_scale = g.slice_channels(av_params, mda, mda)
            av_gate = g.slice_channels(av_params, 2 * mda, md)
        else:
            va_shift = g.slice_channels(va_params, 0, md)
            va_scale = g.slice_channels(va_params, md, md)
            va_gate = g.slice_channels(va_params, 2 * md, md)
            av_shift = g.slice_channels(av_params, 0, mda)
            av_scale = g.slice_channels(av_params, mda, mda)
            av_gate = g.slice_channels(av_params, 2 * mda, mda)

        vis = _apply_gate_sum(g, vis, vis_out_t, v_ca_gt)
        vis_for_va = _apply_scale_shift(
            g,
            g.layer_norm(vis, None, 1e-5, affine=False, out_dtype=trt.float32),
            vis,
            va_scale,
            va_shift,
        )
        aud_for_av = _apply_scale_shift(
            g,
            g.layer_norm(aud, None, 1e-5, affine=False, out_dtype=trt.float32),
            aud,
            av_scale,
            av_shift,
        )
        rq_v = vis_rope if cfg.ca_rope else None
        rk_a = aud_rope if cfg.ca_rope else None
        vis_from_aud = _k6_attention(
            g,
            vis_for_va,
            f"{bp}.va_cross_attention",
            cfg.num_heads,
            hd,
            encoder_hidden=aud_pre_ca,
            rope_q=rq_v,
            rope_kv=rk_a,
        )
        aud_from_vis = _k6_attention(
            g,
            aud_for_av,
            f"{bp}.av_cross_attention",
            cfg.num_heads_a,
            hda,
            encoder_hidden=vis_pre_ca,
            rope_q=rk_a,
            rope_kv=rq_v,
        )
        vis = _apply_gate_sum(g, vis, vis_from_aud, av_gate if cfg.cross_gates else va_gate)
        aud = _apply_gate_sum(g, aud, aud_from_vis, va_gate if cfg.cross_gates else av_gate)

        # 4. Video & Audio feed-forward
        v_ff_in = _apply_scale_shift(
            g,
            g.layer_norm(vis, None, 1e-5, affine=False, out_dtype=trt.float32),
            vis,
            v_ff_sc,
            v_ff_sh,
        )
        vis = _apply_gate_sum(
            g, vis, _k6_feed_forward(g, v_ff_in, f"{bp}.video_dec_block.feed_forward"), v_ff_gt
        )

        a_ff_in = _apply_scale_shift(
            g,
            g.layer_norm(aud, None, 1e-5, affine=False, out_dtype=trt.float32),
            aud,
            a_ff_sc,
            a_ff_sh,
        )
        aud = _apply_gate_sum(
            g, aud, _k6_feed_forward(g, a_ff_in, f"{bp}.audio_dec_block.feed_forward"), a_ff_gt
        )

    g.mark_output(vis, "visual_embed_out", trt.bfloat16)
    g.mark_output(aud, "audio_embed_out", trt.bfloat16)


def populate_dit_output(
    g: Graph,
    cfg: TransformerConfig,
    min_vis_tokens: int,
    max_vis_tokens: int,
    audio_length: int,
) -> None:
    """Final video and audio velocity output heads (`Kandinsky6OutLayer` & `Kandinsky6OutLayerAudio`)."""
    trt = g.trt
    md = cfg.model_dim
    mda = cfg.model_dim_a

    vis = g.add_input(
        "visual_embed",
        trt.bfloat16,
        (1, -1, md),
        bounds=((1, min_vis_tokens, md), (1, min_vis_tokens, md), (1, max_vis_tokens, md)),
    )
    aud = g.add_input("audio_embed", trt.bfloat16, (1, audio_length, mda))
    t_v = g.add_input("video_temb", trt.float32, (1, cfg.time_dim))
    t_a = g.add_input("audio_temb", trt.float32, (1, cfg.time_dim_a))

    v_mod = _modulation(g, t_v, "out_layer.modulation")
    v_shift = g.slice_channels(v_mod, 0, md)
    v_scale = g.slice_channels(v_mod, md, md)
    v_in = _apply_scale_shift(
        g, g.layer_norm(vis, None, 1e-5, affine=False, out_dtype=trt.float32), vis, v_scale, v_shift
    )
    # Output packed patches [1, N_vis, out_visual_dim * prod(patch_size)] in FP32 for PiFlow rollout.
    v_patches = g.linear(v_in, "out_layer.out_layer", compute_dtype=trt.bfloat16)

    a_mod = _modulation(g, t_a, "audio_out_layer.modulation")
    a_shift = g.slice_channels(a_mod, 0, mda)
    a_scale = g.slice_channels(a_mod, mda, mda)
    a_in = _apply_scale_shift(
        g, g.layer_norm(aud, None, 1e-5, affine=False, out_dtype=trt.float32), aud, a_scale, a_shift
    )
    # Kandinsky6OutLayerAudio applies a second LayerNorm after AdaLN affine before projecting.
    a_norm2 = g.layer_norm(a_in, None, 1e-5, affine=False, out_dtype=trt.bfloat16)
    a_out = g.linear(a_norm2, "audio_out_layer.out_layer", compute_dtype=trt.bfloat16)

    g.mark_output(v_patches, "video_patches_out", trt.float32)
    g.mark_output(a_out, "audio_out", trt.float32)
