# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the DiT qualification reference inputs and parity validator."""

from __future__ import annotations

import base64

import numpy as np
from PIL import Image

from families.dit.reference.inputs import records
from families.dit.reference.validation import check_dit_parity


def test_dit_inputs_prefix_and_latent_shape():
    six = records(6)
    assert len(six) == 6
    assert records(1) == six[:1]
    for item in six:
        req = item["request"]
        assert (req["height"], req["width"], req["num_steps"], req["guidance_scale"]) == (256, 256, 25, 4.0)
        raw = base64.b64decode(req["initial_latents_path"]["$file"]["b64"])
        assert len(raw) == 1 * 4 * 32 * 32 * 4


def test_dit_parity_validator_rgb8_ssim_and_mode(tmp_path):
    gate = {"expected_height": 32, "expected_width": 32, "min_psnr_db": 45.0, "min_ssim": 0.995, "min_spatial_std": 12.0}
    ref = np.linspace(0.0, 1.0, 32 * 32 * 3, dtype=np.float32).reshape(32, 32, 3)
    ref_path = tmp_path / "native.npy"
    np.save(ref_path, ref)
    native = {"artifact": str(ref_path)}

    cand_dir = tmp_path / "cand"
    cand_dir.mkdir()
    rgb = np.floor(ref * 255.0 + 0.5).astype(np.uint8)
    Image.fromarray(rgb, mode="RGB").save(cand_dir / "ok.png")
    assert check_dit_parity({"artifact_directory": str(cand_dir), "image_artifacts": ["ok.png"]}, native, gate)[0] is True

    Image.fromarray(rgb[:, :, 0], mode="L").save(cand_dir / "gray.png")
    assert check_dit_parity({"artifact_directory": str(cand_dir), "image_artifacts": ["gray.png"]}, native, gate)[0] is False

    Image.fromarray(255 - rgb, mode="RGB").save(cand_dir / "inv.png")
    assert check_dit_parity({"artifact_directory": str(cand_dir), "image_artifacts": ["inv.png"]}, native, gate)[0] is False

    solid_red = np.broadcast_to(np.array([255, 0, 0], dtype=np.uint8), rgb.shape).copy()
    Image.fromarray(solid_red, mode="RGB").save(cand_dir / "red.png")
    assert check_dit_parity({"artifact_directory": str(cand_dir), "image_artifacts": ["red.png"]}, native, gate)[0] is False
    solid_ref = tmp_path / "solid_ref.npy"
    np.save(solid_ref, solid_red.astype(np.float32) / 255.0)
    assert check_dit_parity({"artifact_directory": str(cand_dir), "image_artifacts": ["red.png"]}, {"artifact": str(solid_ref)}, gate)[0] is None
    assert check_dit_parity(
        {"artifact_directory": str(cand_dir), "image_artifacts": ["ok.png"]},
        native,
        {"expected_height": 256, "expected_width": 256, "min_psnr_db": 45.0, "min_ssim": 0.995, "min_spatial_std": 12.0},
    )[0] is None
    assert check_dit_parity({"artifact_directory": str(cand_dir), "image_artifacts": ["ok.png", "ok.png"]}, native, gate)[0] is False
    assert check_dit_parity({"artifact_directory": str(cand_dir), "image_artifacts": ["missing.png"]}, native, gate)[0] is None
