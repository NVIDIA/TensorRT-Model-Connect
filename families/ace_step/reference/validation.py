# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stereo waveform parity validator for ACE-Step XL Turbo qualification."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np


def _load_stereo_waveform(observation: Mapping[str, Any]) -> tuple[np.ndarray | None, str | None]:
    audio_path = observation.get("audio_artifact")
    if isinstance(audio_path, str) and audio_path:
        path = Path(audio_path)
        directory = observation.get("artifact_directory")
        if not path.is_absolute() and directory:
            path = Path(str(directory)) / path
        if not path.is_file():
            return None, f"audio artifact not found: {path}"
        import soundfile as sf

        data, _ = sf.read(str(path), dtype="float32", always_2d=True)
        return np.asarray(data, dtype=np.float64), None
    artifact = observation.get("artifact")
    if isinstance(artifact, str) and artifact:
        path = Path(artifact)
        if not path.is_file():
            return None, f"array artifact not found: {path}"
        arr = np.asarray(np.load(path), dtype=np.float64)
        if arr.ndim == 2 and arr.shape[0] == 2 and arr.shape[1] > 2:
            arr = arr.T
        return arr, None
    return None, "missing audio artifact"


def check_acestep_stereo_parity(
    candidate: Mapping[str, Any],
    native: Mapping[str, Any],
    gate: Mapping[str, Any],
) -> tuple[bool | None, str]:
    """Check stereo shape, RMS floor, cosine similarity, and relative L2 matching E2E thresholds."""
    actual, cand_err = _load_stereo_waveform(candidate)
    expected, ref_err = _load_stereo_waveform(native)
    if expected is None:
        return None, f"native {ref_err}"
    if actual is None:
        return None, f"candidate {cand_err}"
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
