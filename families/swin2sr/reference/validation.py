# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Full-resolution RGB reconstruction parity check for Swin2SR qualification."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np
from PIL import Image


def _load_rgb_samples(observation: Mapping[str, Any] | None) -> tuple[np.ndarray | None, str | None]:
    """Load full-resolution RGB samples in [0, 255] float64 from a kept image artifact."""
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
        if array.ndim != 3 or array.shape[-1] != 3:
            return None, f"unexpected RGB array shape: {list(array.shape)}"
        if not np.isfinite(array).all():
            return None, "non-finite array values"
        return np.floor(np.clip(array, 0.0, 1.0) * 255.0 + 0.5), None
    return None, "missing image artifact"


def check_super_resolution_parity(
    candidate: Mapping[str, Any] | None,
    native: Mapping[str, Any] | None,
    gate: Mapping[str, Any],
) -> tuple[bool | None, str]:
    """Compare full-resolution RGB outputs against the family E2E sample error and MSE limits."""
    actual, cand_error = _load_rgb_samples(candidate)
    expected, ref_error = _load_rgb_samples(native)
    if expected is None:
        return None, f"native {ref_error}"
    if actual is None:
        if cand_error and (cand_error == "non-finite array values" or cand_error.startswith("unexpected PNG mode:")):
            return False, f"candidate {cand_error}"
        return None, f"candidate {cand_error}"
    if actual.shape != expected.shape:
        return False, f"shape differs: {list(actual.shape)} vs {list(expected.shape)}"
    delta = actual - expected
    max_error = float(np.max(np.abs(delta)))
    sample_mse = float(np.mean(delta * delta))
    max_limit = float(gate.get("max_sample_error", 2.0))
    mse_limit = float(gate.get("sample_mse", 0.1))
    ok = max_error <= max_limit and sample_mse <= mse_limit
    return ok, (
        f"max sample error {max_error:.1f} (limit {max_limit:g}), "
        f"sample MSE {sample_mse:.4f} (limit {mse_limit:g})"
    )
