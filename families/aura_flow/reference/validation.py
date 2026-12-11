# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Full-resolution RGB8 PSNR and spatial-std parity validator for AuraFlow qualification."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from PIL import Image


def _load_rgb8(observation: Mapping[str, Any]) -> tuple[np.ndarray | None, str | None]:
    images = observation.get("image_artifacts")
    if isinstance(images, list) and images and isinstance(images[0], str):
        if len(images) != 1:
            return None, f"expected 1 image artifact, got {len(images)}"
        path = Path(images[0])
        directory = observation.get("artifact_directory")
        if not path.is_absolute() and directory:
            path = Path(str(directory)) / path
        if not path.is_file():
            return None, f"image artifact not found: {path}"
        try:
            with Image.open(path) as image:
                if image.mode != "RGB":
                    return None, f"unexpected PNG mode: {image.mode}"
                return np.asarray(image, dtype=np.float64), None
        except OSError as error:
            return None, f"unreadable image artifact: {error}"
    artifact = observation.get("artifact")
    if isinstance(artifact, str) and artifact:
        path = Path(artifact)
        if not path.is_file():
            return None, f"array artifact not found: {path}"
        try:
            array = np.asarray(np.load(path), dtype=np.float64)
        except (OSError, ValueError) as error:
            return None, f"unreadable array artifact: {error}"
        if array.ndim == 4 and array.shape[0] == 1:
            array = array[0]
        if array.ndim != 3 or array.shape[2] != 3:
            return None, f"unexpected image array shape: {list(array.shape)}"
        if not np.isfinite(array).all():
            return None, "non-finite array values"
        if array.min() < -1e-4 or array.max() > 1.0 + 1e-4:
            return None, "array values outside [0, 1]"
        return np.floor(np.clip(array, 0.0, 1.0) * 255.0 + 0.5), None
    return None, "missing full-resolution image artifact"


def check_auraflow_parity(
    candidate: Mapping[str, Any],
    native: Mapping[str, Any],
    gate: Mapping[str, Any],
) -> tuple[bool | None, str]:
    """Compare full-resolution RGB8 AuraFlow outputs against resolution, spatial-std, and PSNR floors."""
    actual, cand_error = _load_rgb8(candidate)
    expected, ref_error = _load_rgb8(native)
    if expected is None:
        return None, f"native {ref_error}"
    if actual is None:
        if cand_error and (
            cand_error in ("non-finite array values", "array values outside [0, 1]")
            or cand_error.startswith(("unexpected PNG mode:", "expected 1 image artifact"))
        ):
            return False, f"candidate {cand_error}"
        return None, f"candidate {cand_error}"
    exp_shape = (int(gate.get("expected_height", 768)), int(gate.get("expected_width", 768)), 3)
    if expected.shape != exp_shape:
        return None, f"native shape {list(expected.shape)} != expected {list(exp_shape)}"
    if actual.shape != exp_shape:
        return False, f"candidate shape {list(actual.shape)} != expected {list(exp_shape)}"
    min_std = float(gate.get("min_spatial_std", 5.0))
    ref_std = float(expected.std(axis=(0, 1)).mean())
    cand_std = float(actual.std(axis=(0, 1)).mean())
    if ref_std <= min_std:
        return None, f"native image spatially flat (channel std {ref_std:.2f} <= {min_std:.1f})"
    if cand_std <= min_std:
        return False, f"candidate image spatially flat (channel std {cand_std:.2f} <= {min_std:.1f})"
    mse = float(np.mean(np.square(actual - expected)))
    psnr = 99.0 if mse == 0.0 else float(10.0 * math.log10((255.0**2) / mse))
    min_psnr = float(gate.get("min_psnr_db", 38.0))
    ok = psnr >= min_psnr
    return ok, f"psnr {psnr:.2f} dB (min {min_psnr:.1f} dB), std {cand_std:.1f} (> {min_std:.1f})"
