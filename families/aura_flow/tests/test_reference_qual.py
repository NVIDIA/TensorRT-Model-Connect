# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the AuraFlow qualification reference inputs and parity validator."""

from __future__ import annotations

import base64

import numpy as np
from PIL import Image

from families.aura_flow.reference.inputs import records
from families.aura_flow.reference.validation import check_auraflow_parity


def test_auraflow_inputs_prefix_and_latent_shape():
    five = records(5)
    assert len(five) == 5
    assert records(1) == five[:1]
    for item in five:
        req = item["request"]
        assert (req["height"], req["width"], req["num_steps"]) == (768, 768, 30)
        assert req["guidance_scale"] == 3.5
        raw = base64.b64decode(req["initial_latents_path"]["$file"]["b64"])
        assert len(raw) == 1 * 4 * 96 * 96 * 4


def test_auraflow_parity_validator_rgb8_and_mode(tmp_path):
    gate = {"expected_height": 32, "expected_width": 32, "min_psnr_db": 38.0, "min_spatial_std": 5.0}
    ref = np.linspace(0.0, 1.0, 32 * 32 * 3, dtype=np.float32).reshape(32, 32, 3)
    ref_path = tmp_path / "native.npy"
    np.save(ref_path, ref)
    native = {"artifact": str(ref_path)}

    cand_dir = tmp_path / "cand"
    cand_dir.mkdir()
    rgb = np.floor(ref * 255.0 + 0.5).astype(np.uint8)
    Image.fromarray(rgb, mode="RGB").save(cand_dir / "ok.png")
    assert check_auraflow_parity({"artifact_directory": str(cand_dir), "image_artifacts": ["ok.png"]}, native, gate)[0] is True

    # Matching undersized images must fail against the configured 768x768 target.
    assert check_auraflow_parity(
        {"artifact_directory": str(cand_dir), "image_artifacts": ["ok.png"]},
        native,
        {"expected_height": 768, "expected_width": 768, "min_psnr_db": 38.0, "min_spatial_std": 5.0},
    )[0] is None

    # Matching all-black or solid-red collapsed images must be rejected.
    zeros = np.zeros_like(rgb)
    Image.fromarray(zeros, mode="RGB").save(cand_dir / "black.png")
    black_ref = tmp_path / "black_ref.npy"
    np.save(black_ref, zeros.astype(np.float32))
    assert check_auraflow_parity({"artifact_directory": str(cand_dir), "image_artifacts": ["black.png"]}, native, gate)[0] is False
    assert check_auraflow_parity({"artifact_directory": str(cand_dir), "image_artifacts": ["black.png"]}, {"artifact": str(black_ref)}, gate)[0] is None

    solid_red = np.broadcast_to(np.array([255, 0, 0], dtype=np.uint8), rgb.shape).copy()
    Image.fromarray(solid_red, mode="RGB").save(cand_dir / "red.png")
    assert check_auraflow_parity({"artifact_directory": str(cand_dir), "image_artifacts": ["red.png"]}, native, gate)[0] is False

    Image.fromarray(rgb[:, :, 0], mode="L").save(cand_dir / "gray.png")
    assert check_auraflow_parity({"artifact_directory": str(cand_dir), "image_artifacts": ["gray.png"]}, native, gate)[0] is False

    Image.fromarray(255 - rgb, mode="RGB").save(cand_dir / "inv.png")
    assert check_auraflow_parity({"artifact_directory": str(cand_dir), "image_artifacts": ["inv.png"]}, native, gate)[0] is False
    assert check_auraflow_parity({"artifact_directory": str(cand_dir), "image_artifacts": ["missing.png"]}, native, gate)[0] is None
