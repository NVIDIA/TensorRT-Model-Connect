# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sample-aligned time-domain waveform parity validator for UnivNet qualification."""

from __future__ import annotations

import math
from pathlib import Path
import struct
from typing import Any, Mapping

import numpy as np

SAMPLE_RATE = 24000
EXPECTED_SAMPLES = 256 * 256


def _read_wav(path: Path) -> tuple[np.ndarray, int]:
    data = path.read_bytes()
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError(f"not a RIFF/WAVE file: {path}")
    limit = min(len(data), struct.unpack_from("<I", data, 4)[0] + 8)
    offset = 12
    fmt = None
    payload = None
    while offset + 8 <= limit:
        kind, size = struct.unpack_from("<4sI", data, offset)
        offset += 8
        end = offset + size
        if end > limit:
            raise ValueError(f"truncated WAV chunk in {path}")
        if kind == b"fmt " and size >= 16:
            fmt = struct.unpack_from("<HHIIHH", data, offset)
        elif kind == b"data":
            payload = data[offset:end]
        offset = end + (size % 2)
    if fmt is None or payload is None:
        raise ValueError(f"missing fmt/data chunk in {path}")
    audio_format, channels, rate, _, _, bits = fmt
    if channels != 1:
        raise ValueError(f"expected mono WAV, got {channels} channels")
    if audio_format == 3 and bits == 32:
        samples = np.frombuffer(payload, dtype="<f4").astype(np.float32, copy=True)
    elif audio_format == 1 and bits == 16:
        samples = np.frombuffer(payload, dtype="<i2").astype(np.float32) / np.float32(32768.0)
    else:
        raise ValueError(f"unsupported WAV format={audio_format}, bits={bits}")
    return samples, int(rate)


def _load_waveform(observation: Mapping[str, Any]) -> tuple[np.ndarray | None, int | None, str | None]:
    wav_name = observation.get("audio_artifact")
    if isinstance(wav_name, str) and wav_name:
        path = Path(wav_name)
        directory = observation.get("artifact_directory")
        if not path.is_absolute() and directory:
            path = Path(str(directory)) / path
        if not path.is_file():
            return None, None, f"audio artifact not found: {path}"
        try:
            samples, rate = _read_wav(path)
        except (OSError, ValueError) as error:
            return None, None, f"unreadable audio artifact: {error}"
        if not np.isfinite(samples).all():
            return None, None, "non-finite waveform samples"
        return samples, rate, None
    artifact = observation.get("artifact")
    if isinstance(artifact, str) and artifact:
        path = Path(artifact)
        if not path.is_file():
            return None, None, f"array artifact not found: {path}"
        try:
            samples = np.asarray(np.load(path), dtype=np.float32).reshape(-1)
        except (OSError, ValueError) as error:
            return None, None, f"unreadable array artifact: {error}"
        if not np.isfinite(samples).all():
            return None, None, "non-finite waveform samples"
        rate = int(observation.get("sample_rate") or SAMPLE_RATE)
        return samples, rate, None
    return None, None, "missing waveform artifact"


def check_univnet_waveform(
    candidate: Mapping[str, Any],
    native: Mapping[str, Any],
    gate: Mapping[str, Any],
) -> tuple[bool | None, str]:
    """Compare time-domain sample-aligned UnivNet waveforms against the family E2E tolerances."""
    actual, cand_rate, cand_err = _load_waveform(candidate)
    expected, ref_rate, ref_err = _load_waveform(native)
    if expected is None:
        return None, f"native {ref_err}"
    if actual is None:
        if cand_err and (cand_err == "non-finite waveform samples" or cand_err.startswith("unreadable audio artifact:")):
            return False, f"candidate {cand_err}"
        return None, f"candidate {cand_err}"
    expected_rate = int(gate.get("sample_rate", SAMPLE_RATE))
    if ref_rate != expected_rate:
        return None, f"native sample_rate {ref_rate} != {expected_rate}"
    if cand_rate != expected_rate:
        return False, f"candidate sample_rate {cand_rate} != {expected_rate}"
    expected_samples = int(gate.get("expected_samples", EXPECTED_SAMPLES))
    if expected.size != expected_samples:
        return None, f"native samples {expected.size} != {expected_samples}"
    if actual.size != expected_samples:
        return False, f"candidate samples {actual.size} != {expected_samples}"
    a64 = actual.astype(np.float64)
    e64 = expected.astype(np.float64)
    diff = a64 - e64
    max_abs = float(np.max(np.abs(diff)))
    signal_power = float(np.mean(e64 * e64))
    noise_power = float(np.mean(diff * diff))
    if signal_power <= 1e-12:
        return None, "native waveform nearly silent"
    snr_db = 99.0 if noise_power == 0.0 else float(10.0 * math.log10(signal_power / noise_power))
    max_allowed = float(gate.get("max_abs_error", 0.001))
    min_snr = float(gate.get("min_snr_db", 60.0))
    ok = max_abs <= max_allowed and snr_db >= min_snr
    return ok, f"max_abs {max_abs:.6f} (max {max_allowed}), snr {snr_db:.2f} dB (min {min_snr:.1f} dB)"
