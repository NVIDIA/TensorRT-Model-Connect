# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Full-resolution RGB8 parity validator for GLM-Image qualification (PSNR, SSIM, layout, std)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np
from PIL import Image

from families.glm_image.tests.image_checks import (
    layout_correlation,
    png_levels,
    psnr_db,
    windowed_ssim,
)


def _channel_spatial_std(image: np.ndarray) -> float:
    return float(image.std(axis=(0, 1)).mean())


def _load_rgb_unit(observation: Mapping[str, Any]) -> tuple[np.ndarray | None, str | None]:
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
                return np.asarray(image, dtype=np.float32) / 255.0, None
        except OSError as error:
            return None, f"unreadable image artifact: {error}"
    artifact = observation.get("artifact")
    if isinstance(artifact, str) and artifact:
        path = Path(artifact)
        if not path.is_file():
            return None, f"array artifact not found: {path}"
        try:
            array = np.asarray(np.load(path), dtype=np.float32)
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
        return png_levels(array), None
    return None, "missing full-resolution image artifact"


def check_glm_image_parity(
    candidate: Mapping[str, Any],
    native: Mapping[str, Any],
    gate: Mapping[str, Any],
) -> tuple[bool | None, str]:
    """Compare full-resolution RGB8 GLM-Image outputs against the family E2E thresholds."""
    actual, cand_error = _load_rgb_unit(candidate)
    expected, ref_error = _load_rgb_unit(native)
    if expected is None:
        return None, f"native {ref_error}"
    if actual is None:
        if cand_error and (
            cand_error in ("non-finite array values", "array values outside [0, 1]")
            or cand_error.startswith(("unexpected PNG mode:", "expected 1 image artifact"))
        ):
            return False, f"candidate {cand_error}"
        return None, f"candidate {cand_error}"
    exp_shape = (int(gate.get("expected_height", 1024)), int(gate.get("expected_width", 1024)), 3)
    if expected.shape != exp_shape:
        return None, f"native shape {list(expected.shape)} != expected {list(exp_shape)}"
    if actual.shape != exp_shape:
        return False, f"candidate shape {list(actual.shape)} != expected {list(exp_shape)}"
    min_std = float(gate.get("min_spatial_std", 0.05))
    cand_std = _channel_spatial_std(actual)
    ref_std = _channel_spatial_std(expected)
    if ref_std < min_std:
        return None, f"native channel spatial std {ref_std:.3f} < {min_std:.2f}"
    psnr = psnr_db(actual, expected)
    ssim = windowed_ssim(actual, expected, window=int(gate.get("ssim_window", 8)))
    layout = layout_correlation(actual, expected, block=int(gate.get("layout_block_size", 32)))
    min_psnr = float(gate.get("min_psnr_db", 12.0))
    min_ssim = float(gate.get("min_ssim", 0.50))
    min_layout = float(gate.get("min_layout_correlation", 0.65))
    ok = cand_std >= min_std and psnr >= min_psnr and ssim >= min_ssim and layout >= min_layout
    return (
        ok,
        f"psnr {psnr:.2f} dB (min {min_psnr:.1f}), ssim {ssim:.3f} (min {min_ssim:.2f}), "
        f"layout {layout:.3f} (min {min_layout:.2f}), std {cand_std:.3f} (min {min_std:.2f})",
    )
