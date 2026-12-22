# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Full-video RGB8 PSNR and spatial-std parity validator for FastHunyuan qualification."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from PIL import Image


def _load_video_rgb8(observation: Mapping[str, Any]) -> tuple[np.ndarray | None, str | None]:
    images = observation.get("image_artifacts")
    if isinstance(images, list) and images and all(isinstance(item, str) for item in images):
        directory = observation.get("artifact_directory")
        frames: list[np.ndarray] = []
        for item in images:
            path = Path(item)
            if not path.is_absolute() and directory:
                path = Path(str(directory)) / path
            if not path.is_file():
                return None, f"video frame artifact not found: {path}"
            try:
                with Image.open(path) as image:
                    if image.mode != "RGB":
                        return None, f"unexpected PNG mode: {image.mode}"
                    frames.append(np.asarray(image, dtype=np.float64))
            except OSError as error:
                return None, f"unreadable video frame artifact: {error}"
        return np.stack(frames, axis=0), None
    artifact = observation.get("artifact")
    if isinstance(artifact, str) and artifact:
        path = Path(artifact)
        if not path.is_file():
            return None, f"array artifact not found: {path}"
        try:
            array = np.asarray(np.load(path), dtype=np.float64)
        except (OSError, ValueError) as error:
            return None, f"unreadable array artifact: {error}"
        if array.ndim == 5 and array.shape[0] == 1:
            array = array[0]
        if array.ndim != 4 or array.shape[3] != 3:
            return None, f"unexpected video array shape: {list(array.shape)}"
        if not np.isfinite(array).all():
            return None, "non-finite array values"
        if array.min() < -1e-4 or array.max() > 1.0 + 1e-4:
            return None, "array values outside [0, 1]"
        return np.floor(np.clip(array, 0.0, 1.0) * 255.0 + 0.5), None
    return None, "missing video artifact"


def check_hunyuan_video_parity(
    candidate: Mapping[str, Any],
    native: Mapping[str, Any],
    gate: Mapping[str, Any],
) -> tuple[bool | None, str]:
    """Compare 5-frame 64x64 RGB8 FastHunyuan outputs against the family E2E PSNR and std floors."""
    actual, cand_error = _load_video_rgb8(candidate)
    expected, ref_error = _load_video_rgb8(native)
    if expected is None:
        return None, f"native {ref_error}"
    if actual is None:
        if cand_error and (
            cand_error in ("non-finite array values", "array values outside [0, 1]")
            or cand_error.startswith(("unexpected PNG mode:", "unexpected video array shape:"))
        ):
            return False, f"candidate {cand_error}"
        return None, f"candidate {cand_error}"
    exp_shape = (
        int(gate.get("expected_frames", 5)),
        int(gate.get("expected_height", 64)),
        int(gate.get("expected_width", 64)),
        3,
    )
    if expected.shape != exp_shape:
        return None, f"native shape {list(expected.shape)} != expected {list(exp_shape)}"
    if actual.shape != exp_shape:
        return False, f"candidate shape {list(actual.shape)} != expected {list(exp_shape)}"
    min_std = float(gate.get("min_std", 2.5))
    cand_std = float(actual.std())
    ref_std = float(expected.std())
    if ref_std <= min_std:
        return None, f"native video spatially flat (std {ref_std:.2f} <= {min_std:.1f})"
    if cand_std <= min_std:
        return False, f"candidate video spatially flat (std {cand_std:.2f} <= {min_std:.1f})"
    mse = float(np.mean(np.square(actual - expected)))
    psnr = 99.0 if mse == 0.0 else float(10.0 * math.log10((255.0**2) / mse))
    min_psnr = float(gate.get("min_psnr_db", 35.0))
    ok = psnr >= min_psnr
    return ok, f"psnr {psnr:.2f} dB (min {min_psnr:.1f} dB), std {cand_std:.1f}"
