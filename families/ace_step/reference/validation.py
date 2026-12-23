# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stereo waveform parity validator for ACE-Step XL Turbo qualification."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np


def _resolve_contained(
    raw_path: str, directory: Any, *, relative_to_dir: bool
) -> tuple[Path | None, str | None]:
    path = Path(raw_path)
    candidate = (
        (Path(str(directory)) / path).resolve()
        if (relative_to_dir and directory and not path.is_absolute())
        else path.resolve()
    )
    if directory:
        root = Path(str(directory)).resolve()
        if not candidate.is_relative_to(root):
            return None, f"artifact path escapes artifact_directory: {raw_path}"
    return candidate, None


def _load_stereo_waveform(
    observation: Mapping[str, Any],
) -> tuple[np.ndarray | None, int | None, str | None]:
    directory = observation.get("artifact_directory")
    audio_path = observation.get("audio_artifact")
    if isinstance(audio_path, str) and audio_path:
        path, path_err = _resolve_contained(audio_path, directory, relative_to_dir=True)
        if path is None:
            return None, None, path_err
        if not path.is_file():
            return None, None, f"audio artifact not found: {path}"
        try:
            import soundfile as sf

            data, rate = sf.read(str(path), dtype="float32", always_2d=True)
        except (OSError, ValueError) as error:
            return None, None, f"unreadable audio artifact: {error}"
        return np.asarray(data, dtype=np.float64), int(rate), None
    artifact = observation.get("artifact")
    if isinstance(artifact, str) and artifact:
        path, path_err = _resolve_contained(artifact, directory, relative_to_dir=False)
        if path is None:
            return None, None, path_err
        if not path.is_file():
            return None, None, f"array artifact not found: {path}"
        try:
            arr = np.asarray(np.load(path, allow_pickle=False), dtype=np.float64)
        except (OSError, ValueError) as error:
            return None, None, f"unreadable array artifact: {error}"
        if arr.ndim == 2 and arr.shape[0] == 2 and arr.shape[1] > 2:
            arr = arr.T
        rate_val = observation.get("sample_rate")
        rate = (
            int(rate_val) if isinstance(rate_val, int) and not isinstance(rate_val, bool) else None
        )
        return arr, rate, None
    return None, None, "missing audio artifact"


def check_acestep_stereo_parity(
    candidate: Mapping[str, Any],
    native: Mapping[str, Any],
    gate: Mapping[str, Any],
) -> tuple[bool | None, str]:
    """Check stereo shape, 48 kHz sample rate, RMS floor, cosine similarity, and relative L2."""
    actual, cand_rate, cand_err = _load_stereo_waveform(candidate)
    expected, ref_rate, ref_err = _load_stereo_waveform(native)
    if expected is None:
        return None, f"native {ref_err}"
    if actual is None:
        return None, f"candidate {cand_err}"
    expected_rate = int(gate.get("sample_rate", 48000))
    if ref_rate != expected_rate:
        return None, f"native sample_rate {ref_rate} != expected {expected_rate}"
    if cand_rate != expected_rate:
        return False, f"candidate sample_rate {cand_rate} != expected {expected_rate}"
    if expected.ndim != 2 or expected.shape[1] != 2:
        return None, f"native waveform is not stereo: {list(expected.shape)}"
    if actual.shape != expected.shape:
        return False, f"candidate shape {list(actual.shape)} != expected {list(expected.shape)}"
    if not np.isfinite(expected).all():
        return None, "native waveform contains non-finite values"
    if not np.isfinite(actual).all():
        return False, "candidate waveform contains non-finite values"

    min_rms = float(gate.get("waveform_rms_min", 0.001))
    min_cosine = float(gate.get("waveform_cosine_min", 0.93))
    max_rel_l2 = float(gate.get("waveform_relative_l2_max", 0.38))

    ref_rms = float(np.sqrt(np.mean(np.square(expected))))
    cand_rms = float(np.sqrt(np.mean(np.square(actual))))
    if ref_rms < min_rms:
        return None, f"native RMS {ref_rms:.6f} < {min_rms}"
    if cand_rms < min_rms:
        return False, f"candidate RMS {cand_rms:.6f} < {min_rms}"

    a = actual.ravel()
    b = expected.ravel()
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    cosine = float(np.dot(a, b) / denom) if denom > 0.0 else 0.0
    rel_l2 = float(np.linalg.norm(a - b) / np.linalg.norm(b))
    ok = cosine >= min_cosine and rel_l2 <= max_rel_l2
    return (
        ok,
        f"stereo cosine {cosine:.4f} (min {min_cosine:.2f}), rel_l2 {rel_l2:.4f} (max {max_rel_l2:.2f})",
    )
