# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the X-Codec qualification waveform parity validator."""

from __future__ import annotations

import struct

import numpy as np

from families.xcodec.reference.validation import check_xcodec_waveform


def _write_f32_wav(path, samples: np.ndarray, rate: int = 16000) -> None:
    payload = np.asarray(samples, dtype="<f4").tobytes()
    path.write_bytes(
        struct.pack(
            "<4sI4s4sIHHIIHH4sI",
            b"RIFF", 36 + len(payload), b"WAVE", b"fmt ", 16, 3, 1,
            rate, rate * 4, 4, 32, b"data", len(payload),
        )
        + payload
    )


def test_xcodec_waveform_validator_rejects_time_reversed_and_wrong_rate(tmp_path):
    gate = {"sample_rate": 16000, "waveform_atol": 0.0005, "waveform_rtol": 0.0001}
    t = np.linspace(0.0, 1.0, 4096, dtype=np.float32)
    ref = (np.sin(2.0 * np.pi * 220.0 * t) * (0.2 + 0.6 * t)).astype(np.float32)
    ref_path = tmp_path / "native.npy"
    np.save(ref_path, ref)
    native = {"artifact": str(ref_path), "sample_rate": 16000}

    cand_dir = tmp_path / "cand"
    cand_dir.mkdir()
    _write_f32_wav(cand_dir / "ok.wav", ref + 1e-4, 16000)
    assert check_xcodec_waveform({"artifact_directory": str(cand_dir), "audio_artifact": "ok.wav"}, native, gate)[0] is True

    # Time-reversed audio keeps identical duration/RMS/spectrum but must fail sample-aligned parity.
    _write_f32_wav(cand_dir / "rev.wav", ref[::-1], 16000)
    assert check_xcodec_waveform({"artifact_directory": str(cand_dir), "audio_artifact": "rev.wav"}, native, gate)[0] is False

    _write_f32_wav(cand_dir / "bad_rate.wav", ref, 24000)
    assert check_xcodec_waveform({"artifact_directory": str(cand_dir), "audio_artifact": "bad_rate.wav"}, native, gate)[0] is False
    assert check_xcodec_waveform({"artifact_directory": str(cand_dir), "audio_artifact": "missing.wav"}, native, gate)[0] is None
