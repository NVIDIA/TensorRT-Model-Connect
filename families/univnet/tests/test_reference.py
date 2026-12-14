# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the UnivNet qualification reference adapter and waveform parity validator."""

from __future__ import annotations

import struct

import numpy as np

from families.univnet.reference.adapter import gaussian_noise
from families.univnet.reference.validation import check_univnet_waveform


def _write_f32_wav(path, samples: np.ndarray, rate: int = 24000) -> None:
    payload = np.asarray(samples, dtype="<f4").tobytes()
    path.write_bytes(
        struct.pack(
            "<4sI4s4sIHHIIHH4sI",
            b"RIFF", 36 + len(payload), b"WAVE", b"fmt ", 16, 3, 1,
            rate, rate * 4, 4, 32, b"data", len(payload),
        )
        + payload
    )


def test_univnet_gaussian_noise_deterministic_and_finite():
    a = gaussian_noise(256, 42)
    b = gaussian_noise(256, 42)
    c = gaussian_noise(256, 43)
    assert a.shape == (256, 64)
    assert a.dtype == np.float32
    assert np.isfinite(a).all()
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


def test_univnet_waveform_validator_rejects_time_reversed_and_wrong_length(tmp_path):
    gate = {"sample_rate": 24000, "expected_samples": 4096, "max_abs_error": 0.001, "min_snr_db": 60.0}
    t = np.linspace(0.0, 1.0, 4096, dtype=np.float32)
    ref = (np.sin(2.0 * np.pi * 220.0 * t) * (0.2 + 0.6 * t)).astype(np.float32)
    ref_path = tmp_path / "native.npy"
    np.save(ref_path, ref)
    native = {"artifact": str(ref_path), "sample_rate": 24000}

    cand_dir = tmp_path / "cand"
    cand_dir.mkdir()
    _write_f32_wav(cand_dir / "ok.wav", ref + 1e-4, 24000)
    assert check_univnet_waveform({"artifact_directory": str(cand_dir), "audio_artifact": "ok.wav"}, native, gate)[0] is True

    _write_f32_wav(cand_dir / "rev.wav", ref[::-1], 24000)
    assert check_univnet_waveform({"artifact_directory": str(cand_dir), "audio_artifact": "rev.wav"}, native, gate)[0] is False

    _write_f32_wav(cand_dir / "short.wav", ref[:2048], 24000)
    assert check_univnet_waveform({"artifact_directory": str(cand_dir), "audio_artifact": "short.wav"}, native, gate)[0] is False
    assert check_univnet_waveform({"artifact_directory": str(cand_dir), "audio_artifact": "missing.wav"}, native, gate)[0] is None
