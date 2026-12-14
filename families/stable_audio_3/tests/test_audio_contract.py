# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit checks for the Stable Audio 3 waveform comparison and WAV encoding."""

from pathlib import Path

import numpy as np
import pytest

from families.stable_audio_3.tests import test_e2e as e2e


def test_contract_metrics_are_strict() -> None:
    time = np.arange(e2e.SAMPLE_RATE, dtype=np.float64) / e2e.SAMPLE_RATE
    tone = 0.2 * np.sin(2.0 * np.pi * 440.0 * time)
    stereo = np.stack([tone, 0.5 * tone], axis=1).astype(np.float32)
    assert e2e.snr_db(stereo, stereo) == float("inf")
    assert e2e.spectral_correlation(stereo, stereo) > 0.999999
    noise = np.random.default_rng(0).standard_normal(stereo.shape).astype(np.float32) * 0.2
    assert e2e.snr_db(noise, stereo) < 1.0
    thresholds = e2e.DEFAULT_THRESHOLDS
    assert e2e.spectral_correlation(noise, stereo) < thresholds["contract_min_spectral_correlation"]
    with pytest.raises(AssertionError):
        e2e._assert_audio_health(stereo[:, :1], e2e.SAMPLE_RATE, {"duration": 1.0}, thresholds)
    with pytest.raises(AssertionError):
        e2e._assert_audio_health(stereo, e2e.SAMPLE_RATE, {"duration": 2.0}, thresholds)
    e2e._assert_audio_health(stereo, e2e.SAMPLE_RATE, {"duration": 1.0}, thresholds)


def test_float_wav_round_trips(tmp_path: Path) -> None:
    samples = np.linspace(-1.0, 1.0, 20, dtype=np.float32).reshape(10, 2)
    path = tmp_path / "clip.wav"
    e2e.write_float_wav(path, samples, e2e.SAMPLE_RATE)
    restored, rate = e2e.read_float_wav(path)
    assert rate == e2e.SAMPLE_RATE
    np.testing.assert_array_equal(restored, samples)


def test_spectral_correlation_rejects_a_silent_channel() -> None:
    time = np.arange(e2e.SAMPLE_RATE, dtype=np.float64) / e2e.SAMPLE_RATE
    tone = (0.2 * np.sin(2.0 * np.pi * 440.0 * time)).astype(np.float32)
    reference = np.stack([tone, tone], axis=1)
    native = np.stack([tone, np.zeros_like(tone)], axis=1)
    score = e2e.spectral_correlation(native, reference)
    assert np.isfinite(score)
    assert score < e2e.DEFAULT_THRESHOLDS["contract_min_spectral_correlation"]
