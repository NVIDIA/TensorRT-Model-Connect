# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deterministic waveform parity validator for Dia 1.6B FP32 dialogue synthesis."""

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


def _load_mono_waveform(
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

            data, rate = sf.read(str(path), dtype="float32")
        except (OSError, ValueError) as error:
            return None, None, f"unreadable audio artifact: {error}"
        return np.asarray(data, dtype=np.float64).reshape(-1), int(rate), None
    artifact = observation.get("artifact")
    if isinstance(artifact, str) and artifact:
        path, path_err = _resolve_contained(artifact, directory, relative_to_dir=False)
        if path is None:
            return None, None, path_err
        if not path.is_file():
            return None, None, f"array artifact not found: {path}"
        try:
            arr = np.asarray(np.load(path, allow_pickle=False), dtype=np.float64).reshape(-1)
        except (OSError, ValueError) as error:
            return None, None, f"unreadable array artifact: {error}"
        rate_val = observation.get("sample_rate")
        rate = (
            int(rate_val) if isinstance(rate_val, int) and not isinstance(rate_val, bool) else None
        )
        return arr, rate, None
    return None, None, "missing audio artifact"


def check_dia_waveform_parity(
    candidate: Mapping[str, Any],
    native: Mapping[str, Any],
    gate: Mapping[str, Any],
) -> tuple[bool | None, str]:
    """Compare deterministic FP32 Dia waveforms (44.1 kHz, non-silent RMS, cosine, max abs error)."""
    actual, cand_rate, cand_err = _load_mono_waveform(candidate)
    expected, ref_rate, ref_err = _load_mono_waveform(native)
    if expected is None:
        return None, f"native {ref_err}"
    if actual is None:
        return None, f"candidate {cand_err}"
    expected_rate = int(gate.get("sample_rate", 44100))
    if ref_rate != expected_rate:
        return None, f"native sample_rate {ref_rate} != {expected_rate}"
    if cand_rate != expected_rate:
        return False, f"candidate sample_rate {cand_rate} != {expected_rate}"
    if not np.isfinite(expected).all():
        return None, "native waveform contains non-finite values"
    if not np.isfinite(actual).all():
        return False, "candidate waveform contains non-finite values"
    if actual.shape != expected.shape or expected.size == 0:
        return False, f"waveform length mismatch: candidate={actual.size} native={expected.size}"
    min_rms = float(gate.get("min_rms", 0.005))
    ref_rms = float(np.sqrt(np.mean(np.square(expected))))
    cand_rms = float(np.sqrt(np.mean(np.square(actual))))
    if ref_rms < min_rms:
        return None, f"native waveform silent (RMS {ref_rms:.6f} < {min_rms})"
    if cand_rms < min_rms:
        return False, f"candidate waveform silent (RMS {cand_rms:.6f} < {min_rms})"
    rms_ratio = cand_rms / ref_rms
    min_ratio = float(gate.get("min_rms_ratio", 0.85))
    max_ratio = float(gate.get("max_rms_ratio", 1.15))
    if not (min_ratio <= rms_ratio <= max_ratio):
        return (
            False,
            f"candidate RMS ratio {rms_ratio:.4f} outside [{min_ratio}, {max_ratio}]"
            f" (candidate={cand_rms:.6f}, native={ref_rms:.6f})",
        )
    denom = float(np.linalg.norm(actual) * np.linalg.norm(expected))
    cosine = float(np.dot(actual, expected) / denom) if denom > 0.0 else 0.0
    max_abs = float(np.max(np.abs(actual - expected)))
    min_cosine = float(gate.get("min_cosine", 0.999))
    max_abs_limit = float(gate.get("max_abs_error", 0.01))
    ok = cosine >= min_cosine and max_abs <= max_abs_limit
    return (
        ok,
        f"cosine {cosine:.6f} (min {min_cosine}), rms_ratio {rms_ratio:.4f},"
        f" max_abs {max_abs:.6f} (max {max_abs_limit})",
    )
