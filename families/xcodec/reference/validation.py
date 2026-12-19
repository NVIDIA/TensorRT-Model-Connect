# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sample-aligned waveform parity validator for X-Codec qualification."""

from __future__ import annotations

from pathlib import Path
import struct
from typing import Any, Mapping

import numpy as np

from families.xcodec.profile import SAMPLE_RATE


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


def check_xcodec_waveform(
    candidate: Mapping[str, Any],
    native: Mapping[str, Any],
    gate: Mapping[str, Any],
) -> tuple[bool | None, str]:
    """Compare time-domain sample-aligned X-Codec waveforms against the family E2E tolerances."""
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
    if actual.shape != expected.shape or actual.size == 0:
        return False, f"waveform length differs: {actual.size} vs {expected.size}"
    atol = float(gate.get("waveform_atol", 0.0005))
    rtol = float(gate.get("waveform_rtol", 0.0001))
    diff = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
    max_abs = float(diff.max())
    ok = bool(np.allclose(actual, expected, rtol=rtol, atol=atol))
    return ok, f"max_abs {max_abs:.6f} (atol {atol}, rtol {rtol}), samples {actual.size}"
