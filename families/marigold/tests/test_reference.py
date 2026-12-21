# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the Marigold qualification reference inputs and validator."""

from __future__ import annotations

import base64

import numpy as np
from PIL import Image

from families.marigold.reference.inputs import records
from families.marigold.reference.validation import check_marigold_appearance_parity


def test_marigold_reference_inputs_cover_all_maps_with_shared_cluster():
    items = records(6)
    assert len(items) == 6
    assert [item["request"]["output"] for item in items] == [
        "albedo", "roughness", "metallicity", "albedo", "roughness", "metallicity",
    ]
    assert {item["cluster"] for item in items} == {"test_img"}
    for item in items:
        req = item["request"]
        assert req["prompt"] == ""
        assert "seed" not in req
        assert req["num_steps"] == 4
        latent_bytes = base64.b64decode(req["initial_latents_path"]["$file"]["b64"])
        assert len(latent_bytes) == 1 * 8 * (384 // 8) * (640 // 8) * 4


def test_marigold_appearance_parity_checker_enforces_psnr_and_rgb_mode(tmp_path):
    gate = {"min_psnr_db": 40.0}
    ref = np.linspace(0.0, 1.0, 16 * 16 * 3, dtype=np.float32).reshape(16, 16, 3)
    ref_path = tmp_path / "native.npy"
    np.save(ref_path, ref)
    native = {"artifact": str(ref_path)}

    cand_dir = tmp_path / "cand"
    cand_dir.mkdir()
    rgb = np.floor(ref * 255.0 + 0.5).astype(np.uint8)
    Image.fromarray(rgb, mode="RGB").save(cand_dir / "output.0.0.png")
    candidate = {"artifact_directory": str(cand_dir), "image_artifacts": ["output.0.0.png"]}
    assert check_marigold_appearance_parity(candidate, native, gate)[0] is True

    # Grayscale or RGBA outputs must fail instead of silently converting to RGB.
    Image.fromarray(rgb[:, :, 0], mode="L").save(cand_dir / "gray.png")
    assert check_marigold_appearance_parity(
        {"artifact_directory": str(cand_dir), "image_artifacts": ["gray.png"]}, native, gate,
    )[0] is False

    Image.fromarray(np.zeros((16, 16, 3), dtype=np.uint8), mode="RGB").save(cand_dir / "zeros.png")
    assert check_marigold_appearance_parity(
        {"artifact_directory": str(cand_dir), "image_artifacts": ["zeros.png"]}, native, gate,
    )[0] is False
    assert check_marigold_appearance_parity(
        {"artifact_directory": str(cand_dir), "image_artifacts": ["missing.png"]}, native, gate,
    )[0] is None
