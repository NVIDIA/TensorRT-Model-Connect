# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pure-NumPy rotary and NoPE attention temperature tables for Llama 4."""

from __future__ import annotations

import math

import numpy as np

from .config import TextConfig, VisionConfig


# Rotary embedding and NoPE scaling formulations follow Hugging Face Transformers v5.2.0
# modeling_llama4.py and modeling_rope_utils.py (Apache 2.0; see families/llama4/NOTICE).


def vision_rope_tables(vcfg: VisionConfig) -> tuple[np.ndarray, np.ndarray]:
    """2D complex rotary cos/sin tables ``[num_patches + 1, 1, head_dim // 2]`` in FP32."""
    if vcfg.num_patches > 16384:
        raise ValueError("Vision patch count exceeds rotary table budget")
    theta32 = np.float32(vcfg.rope_theta)
    if not np.isfinite(theta32) or theta32 <= np.float32(0.0):
        raise ValueError("Vision rope_theta must be positive and finite in FP32")
    idx = vcfg.grid_size
    img_idx = np.arange(idx * idx, dtype=np.int32).reshape(idx * idx, 1)
    img_idx = np.concatenate([img_idx, img_idx[:1]], axis=0)
    img_idx[-1, -1] = -2  # CLS token at the end gets zero angle (cos=1, sin=0)
    frequencies_x = img_idx % idx
    frequencies_y = img_idx // idx
    freq_dim = vcfg.head_dim // 2
    exponents = np.arange(0, freq_dim, 2, dtype=np.float32)[: freq_dim // 2] / np.float32(freq_dim)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        rope_freq = (np.float32(1.0) / np.power(theta32, exponents)).astype(np.float32)
    freqs_x = np.repeat(
        (frequencies_x + 1)[..., None].astype(np.float32) * rope_freq[None, None, :],
        2,
        axis=-1,
    )
    freqs_y = np.repeat(
        (frequencies_y + 1)[..., None].astype(np.float32) * rope_freq[None, None, :],
        2,
        axis=-1,
    )
    freqs = np.concatenate([freqs_x, freqs_y], axis=-1)[..., ::2].astype(np.float32)
    freqs = np.where(img_idx.reshape(-1, 1, 1) < 0, np.float32(0.0), freqs)
    cos = np.cos(freqs).astype(np.float32)
    sin = np.sin(freqs).astype(np.float32)
    if not (np.all(np.isfinite(freqs)) and np.all(np.isfinite(cos)) and np.all(np.isfinite(sin))):
        raise ValueError("Vision rotary frequencies overflowed or became non-finite in FP32")
    return cos, sin


def text_rope_tables(tcfg: TextConfig, capacity: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact FP32 ``cos`` and ``sin`` tables ``[capacity, head_dim // 2]``."""
    dim = tcfg.head_dim
    base = np.float32(tcfg.rope_theta)
    if not np.isfinite(base) or base <= np.float32(0.0):
        raise ValueError("Text rope_theta must be positive and finite in FP32")
    exponents = np.arange(0, dim, 2, dtype=np.float32) / np.float32(dim)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        inv_freq = (np.float32(1.0) / np.power(base, exponents)).astype(np.float32)
    if not np.all(np.isfinite(inv_freq)) or np.any(inv_freq <= np.float32(0.0)):
        raise ValueError("Text rope_theta produces non-finite or non-positive inverse frequencies")

    rs = tcfg.rope_scaling
    if rs.rope_type == "llama3":
        factor = float(rs.factor)
        low_f = float(rs.low_freq_factor)
        high_f = float(rs.high_freq_factor)
        old_ctx = float(rs.original_max_position_embeddings)
        if not all(
            np.isfinite(np.float32(v)) and np.float32(v) > np.float32(0.0)
            for v in (factor, low_f, high_f, old_ctx)
        ):
            raise ValueError("Llama 4 rope_scaling parameters must be positive and finite in FP32")
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            low_wavelen = np.float32(old_ctx / low_f)
            high_wavelen = np.float32(old_ctx / high_f)
            # Match Transformers FP32 tensor ops with Python-float difference (high_f - low_f).
            wavelen = (np.float32(2.0 * math.pi) / inv_freq).astype(np.float32)
            if not (
                np.isfinite(low_wavelen)
                and np.isfinite(high_wavelen)
                and np.all(np.isfinite(wavelen))
            ):
                raise ValueError("Llama 4 RoPE wavelengths or cutoffs overflowed in FP32")
            inv_freq_llama = np.where(
                wavelen > low_wavelen,
                (inv_freq / np.float32(factor)).astype(np.float32),
                inv_freq,
            )
            if high_f > low_f:
                delta = np.float32(high_f - low_f)
                if not np.isfinite(delta) or delta <= np.float32(0.0):
                    raise ValueError(
                        "Llama 4 rope_scaling high_freq_factor - low_freq_factor underflowed in FP32"
                    )
                smooth = ((np.float32(old_ctx) / wavelen - np.float32(low_f)) / delta).astype(
                    np.float32
                )
                smoothed = (
                    (np.float32(1.0) - smooth) * inv_freq_llama / np.float32(factor)
                    + smooth * inv_freq_llama
                ).astype(np.float32)
                is_med = (~(wavelen < high_wavelen)) & (~(wavelen > low_wavelen))
                inv_freq_llama = np.where(is_med, smoothed, inv_freq_llama)
        inv_freq = inv_freq_llama.astype(np.float32)
        if not np.all(np.isfinite(inv_freq)) or np.any(inv_freq <= np.float32(0.0)):
            raise ValueError(
                "Llama 4 scaled RoPE inverse frequencies underflowed or became invalid"
            )

    positions = np.arange(capacity, dtype=np.float32)[:, None]
    with np.errstate(invalid="ignore", over="ignore"):
        angles = (positions * inv_freq[None, :]).astype(np.float32)
        cos = np.cos(angles).astype(np.float32)
        sin = np.sin(angles).astype(np.float32)
    if not (np.all(np.isfinite(angles)) and np.all(np.isfinite(cos)) and np.all(np.isfinite(sin))):
        raise ValueError("Text rotary angles overflowed or became non-finite in FP32")
    return cos, sin


def nope_scale_table(tcfg: TextConfig, capacity: int) -> np.ndarray:
    """Compute FP32 NoPE attention temperature scales ``[capacity, 1, 1]``."""
    pos = np.arange(capacity, dtype=np.float32)
    floor_s = np.float32(tcfg.floor_scale)
    attn_s = np.float32(tcfg.attn_scale)
    if not (np.isfinite(floor_s) and floor_s > np.float32(0.0) and np.isfinite(attn_s)):
        raise ValueError("Llama 4 NoPE temperature tuning parameters must be finite in FP32")
    buckets = np.floor((pos + np.float32(1.0)) / floor_s)
    scales = np.log1p(buckets) * attn_s + np.float32(1.0)
    if not np.all(np.isfinite(scales)):
        raise ValueError("Llama 4 NoPE temperature scale table contains non-finite values")
    return scales.astype(np.float32).reshape(capacity, 1, 1)
