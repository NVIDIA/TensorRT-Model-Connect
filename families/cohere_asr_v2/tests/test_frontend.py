# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for the Slaney mel filterbank and subsampling length arithmetic."""

from __future__ import annotations

import numpy as np
import pytest

from families.cohere_asr_v2.config import EncoderSpec, slaney_mel_filterbank, subsampled_length


def test_slaney_mel_filterbank_properties() -> None:
    fb = slaney_mel_filterbank(
        num_frequency_bins=257,
        num_mel_filters=128,
        sampling_rate=16000,
    )
    assert fb.shape == (128, 257)
    assert fb.dtype == np.float32
    assert np.isfinite(fb).all()
    assert (fb >= 0.0).all()
    # Every mel filter in the 128-bin 16 kHz Slaney bank has positive support.
    assert (fb.max(axis=1) > 0.0).all()
    # Peak frequency bin index is strictly non-decreasing across mel bands.
    peaks = np.argmax(fb, axis=1)
    assert np.all(np.diff(peaks) >= 0)


def test_slaney_mel_filterbank_matches_transformers_when_installed() -> None:
    pytest.importorskip("transformers")
    from transformers.audio_utils import mel_filter_bank

    expected = mel_filter_bank(
        num_frequency_bins=257,
        num_mel_filters=128,
        min_frequency=0.0,
        max_frequency=8000.0,
        sampling_rate=16000,
        norm="slaney",
        mel_scale="slaney",
        dtype=np.float32,
    ).T
    actual = slaney_mel_filterbank(
        num_frequency_bins=257,
        num_mel_filters=128,
        sampling_rate=16000,
    )
    np.testing.assert_array_equal(actual, expected)


def test_subsampled_length_formula() -> None:
    enc = EncoderSpec(
        hidden_size=1280,
        num_hidden_layers=48,
        num_attention_heads=8,
        num_key_value_heads=8,
        head_dim=160,
        intermediate_size=3840,
        num_mel_bins=128,
        subsampling_factor=8,
        subsampling_conv_channels=256,
        subsampling_conv_kernel_size=3,
        subsampling_conv_stride=2,
        conv_kernel_size=9,
        rms_norm_eps=2.0**-32,
        rope_theta=10000.0,
        max_position_embeddings=5000,
    )
    assert subsampled_length(2, enc) == 1
    assert subsampled_length(3, enc) == 1
    assert subsampled_length(8, enc) == 1
    assert subsampled_length(9, enc) == 2
    assert subsampled_length(1001, enc) == 126
    assert subsampled_length(3501, enc) == 438
