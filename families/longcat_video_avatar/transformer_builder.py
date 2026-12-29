# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""LongCatVideoAvatarTransformer3DModel (DiT + AudioProj + inline dual LoRA) TensorRT builders."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from .checkpoint import DiTConfig, SafetensorsStore, compute_rope_3d_cos_sin
from .graph import Graph

if TYPE_CHECKING:
    import tensorrt as trt


def _swiglu_hidden_dim(hidden_size: int, mlp_ratio: int, multiple_of: int = 256) -> int:
    raw = int(2 * (hidden_size * mlp_ratio) / 3)
    return multiple_of * ((raw + multiple_of - 1) // multiple_of)


def build_dit_cond(
    cfg: DiTConfig,
    dit_store: SafetensorsStore,
    logger: trt.Logger,
    *,
    max_seq_len: int,
    num_latent_frames: int,
    stream,
) -> int:
    """Build once-per-generation DiT conditioning engine (y_embedder + audio_proj)."""
    g = Graph(dit_store, logger, workspace_bytes=2 << 30, opt_level=2)
    trt = g.trt
    bf16 = trt.bfloat16
    f32 = trt.float32

    if num_latent_frames < 2:
        raise ValueError(f"AI2V requires num_latent_frames >= 2, got {num_latent_frames}")

    prompt_embeds = g.add_input("prompt_embeds", bf16, (1, max_seq_len, cfg.caption_channels))
    prompt_mask = g.add_input("prompt_attention_mask", f32, (1, max_seq_len))

    # CaptionEmbedder: Linear -> GELU(tanh) -> Linear
    y = g.linear(prompt_embeds, "y_embedder.y_proj.0", bias=True, dtype=bf16)
    y = g.gelu_tanh(y)
    y = g.linear(y, "y_embedder.y_proj.2", bias=True, dtype=bf16)
    if cfg.text_tokens_zero_pad:
        mask_3d = g.reshape(g.cast(prompt_mask, bf16), (1, max_seq_len, 1))
        y = g.mul(y, mask_3d)

    # AudioProjModel:
    # first_frame: [1, 1, audio_window, audio_blocks, audio_channels]
    # latter_frames: [1, N_t - 1, audio_window - 1 + vae_scale, audio_blocks, audio_channels]
    n_noise = num_latent_frames - 1
    seq_len_vf = cfg.audio_window - 1 + cfg.vae_scale
    in_dim_first = cfg.audio_window * cfg.audio_blocks * cfg.audio_channels
    in_dim_vf = seq_len_vf * cfg.audio_blocks * cfg.audio_channels

    a_first = g.add_input(
        "audio_first", bf16, (1, 1, cfg.audio_window, cfg.audio_blocks, cfg.audio_channels)
    )
    a_latter = g.add_input(
        "audio_latter", bf16, (1, n_noise, seq_len_vf, cfg.audio_blocks, cfg.audio_channels)
    )

    h1 = g.relu(g.linear(g.reshape(a_first, (1, in_dim_first)), "audio_proj.proj1", dtype=bf16))
    h1_vf = g.relu(
        g.linear(g.reshape(a_latter, (n_noise, in_dim_vf)), "audio_proj.proj1_vf", dtype=bf16)
    )
    hc = g.concat([h1, h1_vf], axis=0)  # [N_t, audio_intermediate_dim]
    hc = g.relu(g.linear(hc, "audio_proj.proj2", dtype=bf16))
    ctx = g.linear(hc, "audio_proj.proj3", dtype=bf16)
    ctx = g.reshape(ctx, (num_latent_frames, cfg.audio_context_tokens, cfg.audio_output_dim))
    if dit_store.has("audio_proj.norm.weight"):
        ctx = g.layer_norm_fp32(
            ctx, "audio_proj.norm.weight", "audio_proj.norm.bias", 1e-5, out_dtype=bf16
        )

    # For num_cond_latents=1, only noise frames [1:] enter audio cross-attention.
    audio_noise = g.slice(ctx, (1, 0, 0), (n_noise, cfg.audio_context_tokens, cfg.audio_output_dim))

    g.mark_output(y, "y_proj", bf16)
    g.mark_output(audio_noise, "audio_hidden", bf16)
    return g.build_to_stream(stream)


def build_dit_in(
    cfg: DiTConfig,
    dit_store: SafetensorsStore,
    logger: trt.Logger,
    *,
    num_latent_frames: int,
    h_lat: int,
    w_lat: int,
    stream,
) -> int:
    """Build per-step DiT input engine (x_embedder PatchEmbed3D + FP32 t_embedder)."""
    g = Graph(dit_store, logger, workspace_bytes=2 << 30, opt_level=2)
    trt = g.trt
    bf16 = trt.bfloat16
    f32 = trt.float32

    pt, ph, pw = cfg.patch_size
    n_t = num_latent_frames // pt
    n_h = h_lat // ph
    n_w = w_lat // pw
    n_tokens = n_t * n_h * n_w

    latents = g.add_input(
        "hidden_states", bf16, (1, cfg.in_channels, num_latent_frames, h_lat, w_lat)
    )
    timestep = g.add_input("timestep", f32, (1, num_latent_frames))

    # PatchEmbed3D: Conv3d(in_channels -> hidden_size, kernel=patch_size, stride=patch_size) -> [1, N, C]
    x = g.conv3d(
        latents,
        dit_store.read_f32("x_embedder.proj.weight"),
        dit_store.read_f32("x_embedder.proj.bias"),
        stride=cfg.patch_size,
        padding=(0, 0, 0),
        dtype=bf16,
    )
    x = g.transpose(g.reshape(x, (1, cfg.hidden_size, n_tokens)), (0, 2, 1))

    # TimestepEmbedder in FP32: [cos(args), sin(args)] -> Linear -> SiLU -> Linear
    half = cfg.frequency_embedding_size // 2
    freqs = np.exp(-math.log(10000.0) * np.arange(0, half, dtype=np.float32) / float(half))
    t_flat = g.reshape(timestep, (num_latent_frames, 1))
    args = g.mul(t_flat, g.const_f32(freqs.reshape(1, half)))
    cos_a = g.net.add_unary(args, trt.UnaryOperation.COS).get_output(0)
    sin_a = g.net.add_unary(args, trt.UnaryOperation.SIN).get_output(0)
    t_freq = g.concat([cos_a, sin_a], axis=-1)
    t_emb = g.linear(t_freq, "t_embedder.mlp.0", bias=True, dtype=f32)
    t_emb = g.silu(t_emb)
    t_emb = g.linear(t_emb, "t_embedder.mlp.2", bias=True, dtype=f32)
    t_emb = g.reshape(t_emb, (1, num_latent_frames, cfg.adaln_tembed_dim))

    g.mark_output(x, "x", bf16)
    g.mark_output(t_emb, "t_emb", f32)
    return g.build_to_stream(stream)


def build_dit_chunk(
    cfg: DiTConfig,
    dit_store: SafetensorsStore,
    lora_a_store: SafetensorsStore | None,
    lora_b_store: SafetensorsStore | None,
    logger: trt.Logger,
    *,
    block_start: int,
    block_end: int,
    num_latent_frames: int,
    h_lat: int,
    w_lat: int,
    max_seq_len: int,
    stream,
    quant=None,
) -> int:
    """Build a chunk of LongCatSingleStreamBlock layers with inline dual LoRA (DMD + OPSD).

    ``quant`` (a ``quantization.AvatarQuantContext``) makes its recipe projections FP8.
    """
    g = Graph(dit_store, logger, workspace_bytes=6 << 30, opt_level=2)
    g.quant = quant
    trt = g.trt
    bf16 = trt.bfloat16
    f32 = trt.float32

    pt, ph, pw = cfg.patch_size
    n_t = num_latent_frames // pt
    n_h = h_lat // ph
    n_w = w_lat // pw
    s_hw = n_h * n_w
    n_tokens = n_t * s_hw
    n_noise = n_t - 1
    n_noise_tokens = n_noise * s_hw
    head_dim = cfg.hidden_size // cfg.num_heads

    x = g.add_input("x", bf16, (1, n_tokens, cfg.hidden_size))
    y = g.add_input("y", bf16, (1, max_seq_len, cfg.hidden_size))
    t_emb = g.add_input("t_emb", f32, (1, n_t, cfg.adaln_tembed_dim))
    audio_hidden = g.add_input(
        "audio_hidden", bf16, (n_noise, cfg.audio_context_tokens, cfg.audio_output_dim)
    )
    lora_a_scale = g.add_input("lora_a_scale", f32, (1,))
    lora_b_scale = g.add_input("lora_b_scale", f32, (1,))

    cos_np, sin_np = compute_rope_3d_cos_sin(n_t, n_h, n_w, head_dim)
    cos_t = g.const_f32(cos_np)
    sin_t = g.const_f32(sin_np)
    t_emb_noise = g.slice(t_emb, (0, 1, 0), (1, n_noise, cfg.adaln_tembed_dim))

    for blk in range(block_start, block_end):
        p = f"blocks.{blk}"

        # 1. AdaLN modulation (6 params in FP32)
        mod = g.linear(g.silu(t_emb), f"{p}.adaLN_modulation.1", bias=True, dtype=f32)
        mod = g.reshape(mod, (1, n_t, 1, 6 * cfg.hidden_size))
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = g.chunk(mod, 6, axis=-1)

        # 2. Self-attention with causal cond/noise split (num_cond_latents = 1)
        x_4d = g.reshape(x, (1, n_t, s_hw, cfg.hidden_size))
        x_m = g.reshape(
            g.modulate_fp32(x_4d, shift_msa, scale_msa, eps=1e-6, out_dtype=bf16),
            (1, n_tokens, cfg.hidden_size),
        )
        qkv = g.linear_with_dual_lora(
            x_m,
            f"{p}.attn.qkv",
            lora_a_store=lora_a_store,
            lora_b_store=lora_b_store,
            lora_a_scale=lora_a_scale,
            lora_b_scale=lora_b_scale,
            bias=True,
            dtype=bf16,
        )
        q, k, v = g.chunk(qkv, 3, axis=-1)
        q = g.rms_norm_fp32(
            g.reshape(q, (1, n_tokens, cfg.num_heads, head_dim)),
            f"{p}.attn.q_norm.weight",
            1e-6,
            out_dtype=bf16,
        )
        k = g.rms_norm_fp32(
            g.reshape(k, (1, n_tokens, cfg.num_heads, head_dim)),
            f"{p}.attn.k_norm.weight",
            1e-6,
            out_dtype=bf16,
        )

        q = g.transpose(q, (0, 2, 1, 3))
        k = g.transpose(k, (0, 2, 1, 3))
        v = g.transpose(g.reshape(v, (1, n_tokens, cfg.num_heads, head_dim)), (0, 2, 1, 3))

        q = g.apply_rope_3d_fp32(q, cos_t, sin_t)
        k = g.apply_rope_3d_fp32(k, cos_t, sin_t)

        # Cond tokens attend only to cond tokens; noise tokens attend to all tokens.
        q_cond = g.slice(q, (0, 0, 0, 0), (1, cfg.num_heads, s_hw, head_dim))
        k_cond = g.slice(k, (0, 0, 0, 0), (1, cfg.num_heads, s_hw, head_dim))
        v_cond = g.slice(v, (0, 0, 0, 0), (1, cfg.num_heads, s_hw, head_dim))
        q_noise = g.slice(q, (0, 0, s_hw, 0), (1, cfg.num_heads, n_noise_tokens, head_dim))

        out_cond = g.sdpa(q_cond, k_cond, v_cond)
        out_noise = g.sdpa(q_noise, k, v)
        attn_out = g.concat([out_cond, out_noise], axis=2)
        attn_out = g.reshape(g.transpose(attn_out, (0, 2, 1, 3)), (1, n_tokens, cfg.hidden_size))
        attn_out = g.linear_with_dual_lora(
            attn_out,
            f"{p}.attn.proj",
            lora_a_store=lora_a_store,
            lora_b_store=lora_b_store,
            lora_a_scale=lora_a_scale,
            lora_b_scale=lora_b_scale,
            bias=True,
            dtype=bf16,
        )
        attn_4d = g.reshape(g.cast(attn_out, f32), (1, n_t, s_hw, cfg.hidden_size))
        x = g.reshape(
            g.cast(g.add(g.cast(x_4d, f32), g.mul(gate_msa, attn_4d)), bf16),
            (1, n_tokens, cfg.hidden_size),
        )

        # 3. Text cross-attention (applied only to noise tokens; cond tokens untouched)
        x_cond_tok = g.slice(x, (0, 0, 0), (1, s_hw, cfg.hidden_size))
        x_noise_tok = g.slice(x, (0, s_hw, 0), (1, n_noise_tokens, cfg.hidden_size))

        x_crs_norm = g.layer_norm_fp32(
            x_noise_tok,
            f"{p}.pre_crs_attn_norm.weight",
            f"{p}.pre_crs_attn_norm.bias",
            1e-6,
            out_dtype=bf16,
        )
        cq = g.linear_with_dual_lora(
            x_crs_norm,
            f"{p}.cross_attn.q_linear",
            lora_a_store=lora_a_store,
            lora_b_store=lora_b_store,
            lora_a_scale=lora_a_scale,
            lora_b_scale=lora_b_scale,
            bias=True,
            dtype=bf16,
        )
        ckv = g.linear_with_dual_lora(
            y,
            f"{p}.cross_attn.kv_linear",
            lora_a_store=lora_a_store,
            lora_b_store=lora_b_store,
            lora_a_scale=lora_a_scale,
            lora_b_scale=lora_b_scale,
            bias=True,
            dtype=bf16,
        )
        ck, cv = g.chunk(ckv, 2, axis=-1)
        cq = g.rms_norm_fp32(
            g.reshape(cq, (1, n_noise_tokens, cfg.num_heads, head_dim)),
            f"{p}.cross_attn.q_norm.weight",
            1e-6,
            out_dtype=bf16,
        )
        ck = g.rms_norm_fp32(
            g.reshape(ck, (1, max_seq_len, cfg.num_heads, head_dim)),
            f"{p}.cross_attn.k_norm.weight",
            1e-6,
            out_dtype=bf16,
        )

        cq = g.transpose(cq, (0, 2, 1, 3))
        ck = g.transpose(ck, (0, 2, 1, 3))
        cv = g.transpose(g.reshape(cv, (1, max_seq_len, cfg.num_heads, head_dim)), (0, 2, 1, 3))

        crs_out = g.sdpa(cq, ck, cv)
        crs_out = g.reshape(
            g.transpose(crs_out, (0, 2, 1, 3)), (1, n_noise_tokens, cfg.hidden_size)
        )
        crs_out = g.linear_with_dual_lora(
            crs_out,
            f"{p}.cross_attn.proj",
            lora_a_store=lora_a_store,
            lora_b_store=lora_b_store,
            lora_a_scale=lora_a_scale,
            lora_b_scale=lora_b_scale,
            bias=True,
            dtype=bf16,
        )
        x_noise_tok = g.cast(g.add(g.cast(x_noise_tok, f32), g.cast(crs_out, f32)), bf16)

        # 4. Audio cross-attention (per noise latent frame, post-norm AdaLN modulation in FP32)
        a_mod = g.linear(g.silu(t_emb_noise), f"{p}.audio_adaLN_modulation.1", bias=True, dtype=f32)
        a_mod = g.reshape(a_mod, (1, n_noise, 1, 3 * cfg.hidden_size))
        a_shift, a_scale, a_gate = g.chunk(a_mod, 3, axis=-1)

        x_vid_norm = g.layer_norm_fp32(
            x_noise_tok,
            f"{p}.pre_video_crs_attn_norm.weight",
            f"{p}.pre_video_crs_attn_norm.bias",
            1e-6,
            out_dtype=bf16,
        )
        x_vid_frames = g.reshape(x_vid_norm, (n_noise, s_hw, cfg.hidden_size))

        aq = g.linear(x_vid_frames, f"{p}.audio_cross_attn.q_linear", bias=True, dtype=bf16)
        akv = g.linear(audio_hidden, f"{p}.audio_cross_attn.kv_linear", bias=True, dtype=bf16)
        ak, av = g.chunk(akv, 2, axis=-1)
        aq = g.rms_norm_fp32(
            g.reshape(aq, (n_noise, s_hw, cfg.num_heads, head_dim)),
            f"{p}.audio_cross_attn.q_norm.weight",
            1e-6,
            out_dtype=bf16,
        )
        ak = g.rms_norm_fp32(
            g.reshape(ak, (n_noise, cfg.audio_context_tokens, cfg.num_heads, head_dim)),
            f"{p}.audio_cross_attn.k_norm.weight",
            1e-6,
            out_dtype=bf16,
        )

        aq = g.transpose(aq, (0, 2, 1, 3))
        ak = g.transpose(ak, (0, 2, 1, 3))
        av = g.transpose(
            g.reshape(av, (n_noise, cfg.audio_context_tokens, cfg.num_heads, head_dim)),
            (0, 2, 1, 3),
        )
        a_out = g.sdpa(aq, ak, av)
        a_out = g.reshape(g.transpose(a_out, (0, 2, 1, 3)), (n_noise, s_hw, cfg.hidden_size))
        a_out = g.linear(a_out, f"{p}.audio_cross_attn.proj", bias=True, dtype=bf16)
        a_out_4d = g.reshape(a_out, (1, n_noise, s_hw, cfg.hidden_size))
        a_mod_out = g.mul(
            a_gate, g.modulate_fp32(a_out_4d, a_shift, a_scale, eps=1e-6, out_dtype=f32)
        )
        a_mod_out = g.reshape(a_mod_out, (1, n_noise_tokens, cfg.hidden_size))
        x_noise_tok = g.cast(g.add(g.cast(x_noise_tok, f32), a_mod_out), bf16)

        x = g.concat([x_cond_tok, x_noise_tok], axis=1)

        # 5. SwiGLU FFN with AdaLN modulation
        x_4d = g.reshape(x, (1, n_t, s_hw, cfg.hidden_size))
        x_m_ff = g.reshape(
            g.modulate_fp32(x_4d, shift_mlp, scale_mlp, eps=1e-6, out_dtype=bf16),
            (1, n_tokens, cfg.hidden_size),
        )
        w1 = g.linear_with_dual_lora(
            x_m_ff,
            f"{p}.ffn.w1",
            lora_a_store=lora_a_store,
            lora_b_store=lora_b_store,
            lora_a_scale=lora_a_scale,
            lora_b_scale=lora_b_scale,
            bias=False,
            dtype=bf16,
        )
        w3 = g.linear_with_dual_lora(
            x_m_ff,
            f"{p}.ffn.w3",
            lora_a_store=lora_a_store,
            lora_b_store=lora_b_store,
            lora_a_scale=lora_a_scale,
            lora_b_scale=lora_b_scale,
            bias=False,
            dtype=bf16,
        )
        ff = g.linear_with_dual_lora(
            g.mul(g.silu(w1), w3),
            f"{p}.ffn.w2",
            lora_a_store=lora_a_store,
            lora_b_store=lora_b_store,
            lora_a_scale=lora_a_scale,
            lora_b_scale=lora_b_scale,
            bias=False,
            dtype=bf16,
        )
        ff_4d = g.reshape(g.cast(ff, f32), (1, n_t, s_hw, cfg.hidden_size))
        x = g.reshape(
            g.cast(g.add(g.cast(x_4d, f32), g.mul(gate_mlp, ff_4d)), bf16),
            (1, n_tokens, cfg.hidden_size),
        )

    g.mark_output(x, "x_out", bf16)
    return g.build_to_stream(stream)


def build_dit_out(
    cfg: DiTConfig,
    dit_store: SafetensorsStore,
    logger: trt.Logger,
    *,
    num_latent_frames: int,
    h_lat: int,
    w_lat: int,
    stream,
) -> int:
    """Build per-step DiT output engine (FinalLayer_FP32 + unpatchify -> [1, C_out, N_t, H_lat, W_lat] FP32)."""
    g = Graph(dit_store, logger, workspace_bytes=2 << 30, opt_level=2)
    trt = g.trt
    bf16 = trt.bfloat16
    f32 = trt.float32

    pt, ph, pw = cfg.patch_size
    n_t = num_latent_frames // pt
    n_h = h_lat // ph
    n_w = w_lat // pw
    s_hw = n_h * n_w
    n_tokens = n_t * s_hw

    x = g.add_input("x", bf16, (1, n_tokens, cfg.hidden_size))
    t_emb = g.add_input("t_emb", f32, (1, n_t, cfg.adaln_tembed_dim))

    mod = g.linear(g.silu(t_emb), "final_layer.adaLN_modulation.1", bias=True, dtype=f32)
    mod = g.reshape(mod, (1, n_t, 1, 2 * cfg.hidden_size))
    shift, scale = g.chunk(mod, 2, axis=-1)

    x_4d = g.reshape(g.cast(x, f32), (1, n_t, s_hw, cfg.hidden_size))
    x_mod = g.reshape(
        g.modulate_fp32(x_4d, shift, scale, eps=1e-6, out_dtype=f32),
        (1, n_tokens, cfg.hidden_size),
    )
    out = g.linear(x_mod, "final_layer.linear", bias=True, dtype=f32)

    # unpatchify: B (N_t N_h N_w) (T_p H_p W_p C_out) -> B C_out (N_t T_p) (N_h H_p) (N_w W_p)
    out = g.reshape(out, (1, n_t, n_h, n_w, pt, ph, pw, cfg.out_channels))
    out = g.transpose(out, (0, 7, 1, 4, 2, 5, 3, 6))
    out = g.reshape(out, (1, cfg.out_channels, num_latent_frames, h_lat, w_lat))

    g.mark_output(out, "noise_pred", f32)
    return g.build_to_stream(stream)
