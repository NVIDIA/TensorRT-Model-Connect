# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed TensorRT chunk builders for KandinskyImageSRBakedTransformer3DModel."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from .checkpoint import PipelineConfig
from .graph import Graph

if TYPE_CHECKING:
    import tensorrt as trt

DEFAULT_BLOCKS_PER_CHUNK = 10
_RMS_EPS_F32 = float(np.finfo(np.float32).eps)


def dit_chunk_ranges(
    num_blocks: int, blocks_per_chunk: int = DEFAULT_BLOCKS_PER_CHUNK
) -> list[tuple[int, int]]:
    if num_blocks < 1:
        raise ValueError(f"num_blocks must be >= 1, got {num_blocks}")
    if blocks_per_chunk < 1:
        raise ValueError(f"blocks_per_chunk must be >= 1, got {blocks_per_chunk}")
    return [
        (start, min(start + blocks_per_chunk, num_blocks))
        for start in range(0, num_blocks, blocks_per_chunk)
    ]


def compute_rope_cos_sin(cfg: PipelineConfig) -> tuple[np.ndarray, np.ndarray]:
    """Match Diffusers Kandinsky5RoPE3D frequencies and scale_factor division."""
    tcfg = cfg.transformer
    grid_h = tcfg.grid_h
    grid_w = tcfg.grid_w

    def _axis_args(dim: int, length: int, scale: float) -> np.ndarray:
        half = dim // 2
        freqs = np.exp(-math.log(10000.0) * np.arange(half, dtype=np.float32) / float(half))
        pos = np.arange(length, dtype=np.float32)
        return np.outer(pos, freqs).astype(np.float32) / np.float32(scale)

    args_t = _axis_args(tcfg.axes_dims[0], 1, cfg.scale_factor[0])
    args_h = _axis_args(tcfg.axes_dims[1], grid_h, cfg.scale_factor[1])
    args_w = _axis_args(tcfg.axes_dims[2], grid_w, cfg.scale_factor[2])

    bt = np.broadcast_to(args_t.reshape(1, 1, 1, -1), (1, grid_h, grid_w, args_t.shape[1]))
    bh = np.broadcast_to(args_h.reshape(1, grid_h, 1, -1), (1, grid_h, grid_w, args_h.shape[1]))
    bw = np.broadcast_to(args_w.reshape(1, 1, grid_w, -1), (1, grid_h, grid_w, args_w.shape[1]))
    angles = np.concatenate([bt, bh, bw], axis=-1).reshape(1, tcfg.seq_len, 1, tcfg.head_dim // 2)
    return (
        np.ascontiguousarray(np.cos(angles), dtype=np.float32),
        np.ascontiguousarray(np.sin(angles), dtype=np.float32),
    )


def _visual_block(
    g: Graph,
    hidden: trt.ITensor,
    t_idx: trt.ITensor,
    rope_cos: trt.ITensor,
    rope_sin: trt.ITensor,
    cfg: PipelineConfig,
    block_idx: int,
) -> trt.ITensor:
    assert g.store is not None
    fp32 = g.trt.float32
    bf16 = g.trt.bfloat16
    tcfg = cfg.transformer
    d = tcfg.model_dim
    seq_len = tcfg.seq_len
    num_heads = tcfg.num_heads
    head_dim = tcfg.head_dim
    prefix = f"visual_transformer_blocks.{block_idx}"

    mod_table = g.const(g.store.read_f32(f"{prefix}.visual_modulation_table"), bf16)
    mod = g.reshape(g.gather(mod_table, t_idx, axis=0), (1, 1, 6 * d))
    sa_shift = g.cast(g.slice_channels(mod, 0, d), fp32)
    sa_scale = g.cast(g.slice_channels(mod, d, d), fp32)
    sa_gate = g.cast(g.slice_channels(mod, 2 * d, d), fp32)
    ff_shift = g.cast(g.slice_channels(mod, 3 * d, d), fp32)
    ff_scale = g.cast(g.slice_channels(mod, 4 * d, d), fp32)
    ff_gate = g.cast(g.slice_channels(mod, 5 * d, d), fp32)

    norm_sa = g.layer_norm(hidden, eps=1e-5, out_dtype=fp32)
    h_sa = g.add(
        g.mul(norm_sa, g.add(sa_scale, 1.0, out_dtype=fp32), out_dtype=fp32),
        sa_shift,
        out_dtype=bf16,
    )

    sa_prefix = f"{prefix}.self_attention"
    q = g.reshape(
        g.linear(h_sa, f"{sa_prefix}.to_query", compute_dtype=bf16),
        (1, seq_len, num_heads, head_dim),
    )
    k = g.reshape(
        g.linear(h_sa, f"{sa_prefix}.to_key", compute_dtype=bf16),
        (1, seq_len, num_heads, head_dim),
    )
    v = g.reshape(
        g.linear(h_sa, f"{sa_prefix}.to_value", compute_dtype=bf16),
        (1, seq_len, num_heads, head_dim),
    )
    q = g.rms_norm(q, f"{sa_prefix}.query_norm.weight", eps=_RMS_EPS_F32, out_dtype=bf16)
    k = g.rms_norm(k, f"{sa_prefix}.key_norm.weight", eps=_RMS_EPS_F32, out_dtype=bf16)
    q = g.rope_interleaved_2x2(q, rope_cos, rope_sin)
    k = g.rope_interleaved_2x2(k, rope_cos, rope_sin)
    attn = g.sdpa_fused(q, k, v, out_dtype=bf16)
    sa_out = g.linear(
        g.reshape(attn, (1, seq_len, d)), f"{sa_prefix}.out_layer", compute_dtype=bf16
    )
    hidden = g.add(
        g.cast(hidden, fp32),
        g.mul(sa_gate, g.cast(sa_out, fp32), out_dtype=fp32),
        out_dtype=bf16,
    )

    xattn_table = g.const(g.store.read_f32(f"{prefix}.xattn_bias_table"), fp32)
    xattn_bias = g.reshape(g.gather(xattn_table, t_idx, axis=0), (1, 1, d))
    hidden = g.add(g.cast(hidden, fp32), xattn_bias, out_dtype=bf16)

    norm_ff = g.layer_norm(hidden, eps=1e-5, out_dtype=fp32)
    h_ff = g.add(
        g.mul(norm_ff, g.add(ff_scale, 1.0, out_dtype=fp32), out_dtype=fp32),
        ff_shift,
        out_dtype=bf16,
    )
    ff_prefix = f"{prefix}.feed_forward"
    ff_mid = g.gelu_exact(
        g.linear(h_ff, f"{ff_prefix}.in_layer", compute_dtype=bf16, bias=False),
        out_dtype=bf16,
    )
    ff_out = g.linear(ff_mid, f"{ff_prefix}.out_layer", compute_dtype=bf16, bias=False)
    return g.add(
        g.cast(hidden, fp32),
        g.mul(ff_gate, g.cast(ff_out, fp32), out_dtype=fp32),
        out_dtype=bf16,
    )


def populate_dit_chunk(
    g: Graph,
    cfg: PipelineConfig,
    *,
    start_block: int,
    end_block: int,
    is_first: bool,
    is_last: bool,
) -> None:
    assert g.store is not None
    fp32 = g.trt.float32
    bf16 = g.trt.bfloat16
    i32 = g.trt.int32
    tcfg = cfg.transformer
    lat_c = tcfg.in_visual_dim
    lat_size = tcfg.baked_latent_size
    _, ph, pw = tcfg.patch_size
    grid_h = tcfg.grid_h
    grid_w = tcfg.grid_w
    seq_len = tcfg.seq_len
    d = tcfg.model_dim

    t_idx = g.add_input("timestep_index", i32, (1,))
    t_input: trt.ITensor | None = g.add_input("timestep", fp32, (1,)) if is_last else None
    latent_in: trt.ITensor | None = None

    if is_first:
        latent_in = g.add_input("latent", fp32, (1, lat_c, lat_size, lat_size))
        lat_nhwc = g.transpose(g.cast(latent_in, bf16), (0, 2, 3, 1))
        patches = g.reshape(lat_nhwc, (1, grid_h, ph, grid_w, pw, lat_c))
        patches = g.transpose(patches, (0, 1, 3, 2, 4, 5))
        patches = g.reshape(patches, (1, seq_len, ph * pw * lat_c))
        hidden = g.linear(patches, "visual_embeddings.in_layer", compute_dtype=bf16)
    else:
        hidden = g.add_input("hidden_in", bf16, (1, seq_len, d))
        if is_last:
            latent_in = g.add_input("latent", fp32, (1, lat_c, lat_size, lat_size))

    cos_np, sin_np = compute_rope_cos_sin(cfg)
    rope_cos = g.const(cos_np, fp32)
    rope_sin = g.const(sin_np, fp32)

    for block_idx in range(start_block, end_block):
        hidden = _visual_block(g, hidden, t_idx, rope_cos, rope_sin, cfg, block_idx)

    if is_last:
        assert latent_in is not None
        time_table = g.const(g.store.read_f32("time_embed_table"), fp32)
        time_emb = g.gather(time_table, t_idx, axis=0)
        out_mod = g.linear(
            g.silu(time_emb, out_dtype=fp32),
            "out_layer.modulation.out_layer",
            compute_dtype=fp32,
        )
        out_mod = g.reshape(out_mod, (1, 1, 2 * d))
        out_shift = g.slice_channels(out_mod, 0, d)
        out_scale = g.slice_channels(out_mod, d, d)
        norm_out = g.layer_norm(hidden, eps=1e-5, out_dtype=fp32)
        h_out = g.add(
            g.mul(norm_out, g.add(out_scale, 1.0, out_dtype=fp32), out_dtype=fp32),
            out_shift,
            out_dtype=bf16,
        )
        out_patches = g.linear(h_out, "out_layer.out_layer", compute_dtype=bf16)
        # Kandinsky5OutLayer orders the flattened patch dim as (C, pt=1, ph, pw).
        unpatched = g.reshape(out_patches, (1, grid_h, grid_w, tcfg.out_visual_dim, ph, pw))
        unpatched = g.transpose(unpatched, (0, 3, 1, 4, 2, 5))
        velocity = g.reshape(unpatched, (1, tcfg.out_visual_dim, lat_size, lat_size))

        assert t_input is not None
        t_val = g.reshape(t_input, (1, 1, 1, 1))
        corrected = g.sub(
            latent_in,
            g.mul(t_val, g.cast(velocity, fp32), out_dtype=fp32),
            out_dtype=fp32,
        )
        dec_latent = g.mul(corrected, float(1.0 / cfg.vae.scaling_factor), out_dtype=bf16)
        g.mark_output(dec_latent, "decoder_latent", bf16)
    else:
        g.mark_output(hidden, "hidden_out", bf16)
