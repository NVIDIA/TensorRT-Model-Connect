# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# mel_filterbank() is adapted from Hugging Face Transformers v5.2.0
# src/transformers/models/lasr/feature_extraction_lasr.py::linear_to_mel_weight_matrix
# (NumPy port of the JAX mel weight matrix logic):
# Copyright 2025 The HuggingFace Inc. team and Google LLC. All rights reserved.
# Licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0).
# Modifications: parameterized via FrontEnd, Kaldi mel helper inlined, FP32 output with finiteness check.

"""Build-time FP64->FP32 constants for the LASR front end and rotary embeddings."""

from __future__ import annotations

import numpy as np

from .config import MEL_LOWER_HZ, MEL_UPPER_HZ, FrontEnd


def hertz_to_mel_kaldi(freq: np.ndarray | float) -> np.ndarray:
    """Kaldi mel scale matching ``transformers.audio_utils.hertz_to_mel(..., mel_scale='kaldi')``."""
    return 1127.0 * np.log(1.0 + np.asarray(freq, dtype=np.float64) / 700.0)


def hann_window(fe: FrontEnd) -> np.ndarray:
    """Symmetric Hann window (``periodic=False``) of length ``win_length`` in FP32."""
    n = np.arange(fe.win_length, dtype=np.float64)
    win = (0.5 * (1.0 - np.cos(2.0 * np.pi * n / float(fe.win_length - 1)))).astype(np.float32)
    if not np.all(np.isfinite(win)):
        raise ValueError("lasr Hann window contains non-finite values")
    return win


def dft_matrix(fe: FrontEnd) -> np.ndarray:
    """Unwindowed real-DFT kernel ``[2 * bins, win_length]`` (cos rows, then -sin rows) in FP32."""
    n = np.arange(fe.win_length, dtype=np.float64)
    k = np.arange(fe.bins, dtype=np.float64)[:, None]
    angles = 2.0 * np.pi * k * n[None, :] / float(fe.n_fft)
    real = np.cos(angles)
    imag = -np.sin(angles)
    mat = np.concatenate([real, imag], axis=0).astype(np.float32)
    if not np.all(np.isfinite(mat)):
        raise ValueError("lasr DFT matrix contains non-finite values")
    return mat


def dft_basis(fe: FrontEnd) -> np.ndarray:
    """Windowed real-DFT kernel ``[2 * bins, win_length]`` (real rows, then imag rows) in FP32.

    Matches ``torch.fft.rfft(hann_window(win_length, periodic=False) * frame, n=n_fft)`` because
    zero-padding a ``win_length`` frame to ``n_fft`` only contributes terms ``n = 0 .. win_length - 1``.
    """
    n = np.arange(fe.win_length, dtype=np.float64)
    hann = 0.5 * (1.0 - np.cos(2.0 * np.pi * n / float(fe.win_length - 1)))
    k = np.arange(fe.bins, dtype=np.float64)[:, None]
    angles = 2.0 * np.pi * k * n[None, :] / float(fe.n_fft)
    real = np.cos(angles) * hann[None, :]
    imag = -np.sin(angles) * hann[None, :]
    basis = np.concatenate([real, imag], axis=0).astype(np.float32)
    if not np.all(np.isfinite(basis)):
        raise ValueError("lasr DFT basis contains non-finite values")
    return basis


def mel_filterbank(fe: FrontEnd) -> np.ndarray:
    """Kaldi triangular mel filterbank ``[bins, n_mels]`` in FP32, matching ``linear_to_mel_weight_matrix``."""
    bands_to_zero = 1
    nyquist = float(fe.sample_rate) / 2.0
    linear_freqs = np.linspace(0.0, nyquist, fe.bins, dtype=np.float64)[bands_to_zero:]
    spec_mel = hertz_to_mel_kaldi(linear_freqs)[:, None]
    edges = np.linspace(
        float(hertz_to_mel_kaldi(MEL_LOWER_HZ)),
        float(hertz_to_mel_kaldi(MEL_UPPER_HZ)),
        fe.n_mels + 2,
        dtype=np.float64,
    )
    lo = edges[:-2][None, :]
    mid = edges[1:-1][None, :]
    hi = edges[2:][None, :]
    lower_slopes = (spec_mel - lo) / (mid - lo)
    upper_slopes = (hi - spec_mel) / (hi - mid)
    weights = np.maximum(0.0, np.minimum(lower_slopes, upper_slopes))
    padded = np.pad(weights, [[bands_to_zero, 0], [0, 0]]).astype(np.float32)
    if not np.all(np.isfinite(padded)):
        raise ValueError("lasr mel filterbank contains non-finite values")
    return padded


def rope_tables(max_frames: int, head_dim: int, rope_theta: float) -> tuple[np.ndarray, np.ndarray]:
    """Precomputed RoPE ``cos`` and ``sin`` tables of shape ``[max_frames, head_dim]`` in FP32."""
    if max_frames < 1:
        raise ValueError(f"lasr RoPE max_frames must be positive, not {max_frames}")
    if head_dim < 2 or head_dim % 2 != 0:
        raise ValueError(f"lasr RoPE head_dim must be even and >= 2, not {head_dim}")
    theta32 = np.float32(rope_theta)
    if not np.isfinite(theta32) or float(theta32) <= 0.0:
        raise ValueError(f"lasr RoPE rope_theta must be a positive float32, not {rope_theta}")
    exponents = np.arange(0, head_dim, 2, dtype=np.float32) / np.float32(head_dim)
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        denom = np.power(theta32, exponents, dtype=np.float32)
        inv_freq = np.where(denom != np.float32(0.0), np.float32(1.0) / denom, np.float32(np.inf))
        positions = np.arange(max_frames, dtype=np.float32)[:, None]
        freqs = positions * inv_freq[None, :]
        emb = np.concatenate([freqs, freqs], axis=-1)
        cos = np.cos(emb, dtype=np.float32)
        sin = np.sin(emb, dtype=np.float32)
    if not (np.all(np.isfinite(inv_freq)) and np.all(np.isfinite(freqs))
            and np.all(np.isfinite(cos)) and np.all(np.isfinite(sin))):
        raise ValueError("lasr RoPE cos/sin tables contain non-finite values")
    return cos, sin
