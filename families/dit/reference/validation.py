# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Full-resolution RGB8 PSNR and windowed SSIM parity validator for DiT qualification."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from PIL import Image


def _windowed_ssim(a_u8: np.ndarray, b_u8: np.ndarray, window: int = 8) -> float:
    a = a_u8.astype(np.float64) / 255.0
    b = b_u8.astype(np.float64) / 255.0
    h, w, c = a.shape
    c1, c2 = 0.01**2, 0.03**2
    scores: list[float] = []
    for y0 in range(0, h, window):
        for x0 in range(0, w, window):
            pa = a[y0 : min(y0 + window, h), x0 : min(x0 + window, w), :]
            pb = b[y0 : min(y0 + window, h), x0 : min(x0 + window, w), :]
            for ch in range(c):
                va = pa[:, :, ch].ravel()
                vb = pb[:, :, ch].ravel()
                mu_a, mu_b = float(va.mean()), float(vb.mean())
                var_a = float(((va - mu_a) ** 2).mean())
                var_b = float(((vb - mu_b) ** 2).mean())
                cov = float(((va - mu_a) * (vb - mu_b)).mean())
                scores.append(
                    ((2.0 * mu_a * mu_b + c1) * (2.0 * cov + c2))
                    / ((mu_a**2 + mu_b**2 + c1) * (var_a + var_b + c2))
                )
    return float(np.mean(scores))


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


def check_dit_parity(
    candidate: Mapping[str, Any],
    native: Mapping[str, Any],
    gate: Mapping[str, Any],
) -> tuple[bool | None, str]:
    """Compare full-resolution RGB8 DiT outputs against the family E2E PSNR and SSIM floors."""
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
    exp_shape = (int(gate.get("expected_height", 256)), int(gate.get("expected_width", 256)), 3)
    if expected.shape != exp_shape:
        return None, f"native shape {list(expected.shape)} != expected {list(exp_shape)}"
    if actual.shape != exp_shape:
        return False, f"candidate shape {list(actual.shape)} != expected {list(exp_shape)}"
    min_std = float(gate.get("min_spatial_std", 12.0))
    cand_std = float(actual.std(axis=(0, 1)).mean())
    ref_std = float(expected.std(axis=(0, 1)).mean())
    if ref_std <= min_std:
        return None, f"native image spatially flat (channel std {ref_std:.2f} <= {min_std:.1f})"
    if cand_std <= min_std:
        return False, f"candidate image spatially flat (channel std {cand_std:.2f} <= {min_std:.1f})"
    mse = float(np.mean(np.square(actual - expected)))
    psnr = 99.0 if mse == 0.0 else float(10.0 * math.log10((255.0**2) / mse))
    ssim = _windowed_ssim(actual, expected, window=int(gate.get("ssim_window", 8)))
    min_psnr = float(gate.get("min_psnr_db", 38.0))
    min_ssim = float(gate.get("min_ssim", 0.99))
    ok = psnr >= min_psnr and ssim >= min_ssim
    return (
        ok,
        f"psnr {psnr:.2f} dB (min {min_psnr:.1f} dB), ssim {ssim:.5f} (min {min_ssim:.3f}), "
        f"std {cand_std:.1f} (> {min_std:.1f})",
    )
