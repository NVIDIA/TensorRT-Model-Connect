# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Export the family-owned Kaldi Hamming window and triangular mel filters.

The native CPU frontend is compared with the pinned upstream feature extractor
by the family E2E before model execution.
"""

from __future__ import annotations

import numpy as np


def mel_scale(frequency):
    """Kaldi's mel scale. HTK's constants, not Slaney's."""
    return 1127.0 * np.log1p(np.asarray(frequency, dtype=np.float64) / 700.0)


def hamming_window(frame_length: int) -> np.ndarray:
    """Kaldi's symmetric Hamming analysis window."""
    index = np.arange(frame_length, dtype=np.float64)
    return (0.54 - 0.46 * np.cos(2.0 * np.pi * index / (frame_length - 1))).astype(np.float32)


def mel_filters(
    num_mel_bins: int,
    n_fft: int,
    sample_rate: float,
    low_freq: float = 20.0,
    high_freq: float = 0.0,
) -> np.ndarray:
    """Kaldi's triangular mel filter bank, shaped ``[num_mel_bins, n_fft // 2 + 1]``.

    Kaldi builds the triangles over ``n_fft // 2`` bins and never gives the
    Nyquist bin any weight, so the last column is zero by construction rather
    than by truncation. A non-positive ``high_freq`` is an offset from Nyquist,
    which is how the reference spells "up to Nyquist".
    """
    num_fft_bins = n_fft // 2
    nyquist = 0.5 * sample_rate
    if high_freq <= 0.0:
        high_freq += nyquist
    if not 0.0 <= low_freq < high_freq <= nyquist:
        raise ValueError(
            f"fun_asr_nano mel band [{low_freq}, {high_freq}] does not fit under {nyquist} Hz"
        )

    fft_bin_width = sample_rate / n_fft
    mel_low, mel_high = mel_scale(low_freq), mel_scale(high_freq)
    delta = (mel_high - mel_low) / (num_mel_bins + 1)

    left = (mel_low + np.arange(num_mel_bins, dtype=np.float64) * delta)[:, None]
    centre, right = left + delta, left + 2.0 * delta
    bins = mel_scale(fft_bin_width * np.arange(num_fft_bins, dtype=np.float64))[None, :]

    up = (bins - left) / (centre - left)
    down = (right - bins) / (right - centre)
    triangles = np.maximum(0.0, np.minimum(up, down))
    return np.pad(triangles, ((0, 0), (0, 1))).astype(np.float32)
