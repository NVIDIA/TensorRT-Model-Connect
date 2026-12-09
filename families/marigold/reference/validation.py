# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Full-resolution appearance-map PSNR parity check for Marigold qualification."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np
from PIL import Image


def _load_rgb_unit(observation: Mapping[str, Any] | None) -> tuple[np.ndarray | None, str | None]:
    """Load full-resolution RGB pixels in [0, 1] float64 from a kept image artifact."""
    if not isinstance(observation, Mapping):
        return None, "missing observation"
    artifacts = observation.get("image_artifacts")
    directory = observation.get("artifact_directory")
    if isinstance(artifacts, list) and artifacts and isinstance(artifacts[0], str):
        path = Path(artifacts[0])
        if not path.is_absolute() and directory:
            path = Path(str(directory)) / path
        if not path.is_file():
            return None, f"image artifact not found: {path}"
        try:
            with Image.open(path) as image:
                if image.mode != "RGB":
                    return None, f"unexpected PNG mode: {image.mode}"
                return np.asarray(image, dtype=np.float64) / 255.0, None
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
        if array.ndim != 3 or array.shape[-1] != 3:
            return None, f"unexpected RGB array shape: {list(array.shape)}"
        if not np.isfinite(array).all():
            return None, "non-finite array values"
        if bool((array < 0.0).any() or (array > 1.0).any()):
            return None, "array values outside [0, 1]"
        return array, None
    return None, "missing image artifact"


def check_marigold_appearance_parity(
    candidate: Mapping[str, Any] | None,
    native: Mapping[str, Any] | None,
    gate: Mapping[str, Any],
) -> tuple[bool | None, str]:
    """Compare full-resolution appearance maps against the family E2E PSNR floor."""
    actual, cand_error = _load_rgb_unit(candidate)
    expected, ref_error = _load_rgb_unit(native)
    if expected is None:
        return None, f"native {ref_error}"
    if actual is None:
        if cand_error and (
            cand_error in ("non-finite array values", "array values outside [0, 1]")
            or cand_error.startswith("unexpected PNG mode:")
        ):
            return False, f"candidate {cand_error}"
        return None, f"candidate {cand_error}"
    if actual.shape != expected.shape:
        return False, f"shape differs: {list(actual.shape)} vs {list(expected.shape)}"
    mse = float(np.square(actual - expected).mean())
    psnr_db = float(-10.0 * np.log10(max(mse, 1e-20)))
    min_psnr_db = float(gate.get("min_psnr_db", 40.0))
    ok = psnr_db >= min_psnr_db
    return ok, f"PSNR {psnr_db:.2f} dB (min {min_psnr_db:.1f} dB)"
