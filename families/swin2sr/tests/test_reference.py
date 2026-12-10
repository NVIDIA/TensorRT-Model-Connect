# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the Swin2SR qualification reference validator."""

from __future__ import annotations

import numpy as np
from PIL import Image

from families.swin2sr.reference.validation import check_super_resolution_parity


def test_swin2sr_full_resolution_parity_checker(tmp_path):
    gate = {"max_sample_error": 2, "sample_mse": 0.1}
    ref = np.linspace(0.0, 1.0, 16 * 16 * 3, dtype=np.float32).reshape(16, 16, 3)
    ref_path = tmp_path / "native.npy"
    np.save(ref_path, ref)
    native = {"artifact": str(ref_path)}

    cand_dir = tmp_path / "cand"
    cand_dir.mkdir()
    rgb = np.floor(ref * 255.0 + 0.5).astype(np.uint8)
    Image.fromarray(rgb, mode="RGB").save(cand_dir / "output.0.0.png")
    candidate = {"artifact_directory": str(cand_dir), "image_artifacts": ["output.0.0.png"]}
    assert check_super_resolution_parity(candidate, native, gate)[0] is True

    rounded = rgb.copy()
    rounded[0, 0, 0] = min(int(rounded[0, 0, 0]) + 1, 255)
    Image.fromarray(rounded, mode="RGB").save(cand_dir / "rounded.png")
    assert check_super_resolution_parity(
        {"artifact_directory": str(cand_dir), "image_artifacts": ["rounded.png"]}, native, gate,
    )[0] is True

    drifted = rgb.copy()
    drifted[0, 0, 0] = min(int(drifted[0, 0, 0]) + 4, 255)
    Image.fromarray(drifted, mode="RGB").save(cand_dir / "drifted.png")
    assert check_super_resolution_parity(
        {"artifact_directory": str(cand_dir), "image_artifacts": ["drifted.png"]}, native, gate,
    )[0] is False

    shifted = np.where(rgb < 255, rgb + 1, rgb - 1).astype(np.uint8)
    Image.fromarray(shifted, mode="RGB").save(cand_dir / "shifted.png")
    assert check_super_resolution_parity(
        {"artifact_directory": str(cand_dir), "image_artifacts": ["shifted.png"]}, native, gate,
    )[0] is False

    # Non-RGB PNG modes (grayscale or RGBA) must be rejected instead of silently converted.
    Image.fromarray(rgb[:, :, 0], mode="L").save(cand_dir / "gray.png")
    assert check_super_resolution_parity(
        {"artifact_directory": str(cand_dir), "image_artifacts": ["gray.png"]}, native, gate,
    )[0] is False
    rgba = np.concatenate([rgb, np.full((16, 16, 1), 255, dtype=np.uint8)], axis=-1)
    Image.fromarray(rgba, mode="RGBA").save(cand_dir / "rgba.png")
    assert check_super_resolution_parity(
        {"artifact_directory": str(cand_dir), "image_artifacts": ["rgba.png"]}, native, gate,
    )[0] is False

    Image.fromarray(rgb[:8, :8], mode="RGB").save(cand_dir / "small.png")
    assert check_super_resolution_parity(
        {"artifact_directory": str(cand_dir), "image_artifacts": ["small.png"]}, native, gate,
    )[0] is False
    assert check_super_resolution_parity(
        {"artifact_directory": str(cand_dir), "image_artifacts": ["absent.png"]}, native, gate,
    )[0] is None
    assert check_super_resolution_parity(candidate, {"artifact": str(tmp_path / "absent.npy")}, gate)[0] is None
