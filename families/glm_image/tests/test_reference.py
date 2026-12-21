# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the GLM-Image qualification reference inputs and parity validator."""

from __future__ import annotations

import base64

import numpy as np
from PIL import Image

from families.glm_image.reference.inputs import records
from families.glm_image.reference.validation import check_glm_image_parity


def test_glm_image_inputs_prefix_and_latent_shape():
    five = records(5)
    assert len(five) == 5
    assert records(1) == five[:1]
    for item in five:
        req = item["request"]
        assert "guidance_scale" not in req
        assert req["ar_do_sample"] is False
        assert (req["height"], req["width"], req["num_steps"], req["cfg_scale"]) == (1024, 1024, 30, 1.5)
        raw = base64.b64decode(req["initial_latents_path"]["$file"]["b64"])
        assert len(raw) == 1 * 16 * 128 * 128 * 4


def test_glm_image_parity_validator_enforces_metrics_and_rgb_mode(tmp_path):
    gate = {"expected_height": 64, "expected_width": 64, "min_psnr_db": 12.0, "min_ssim": 0.50, "min_layout_correlation": 0.65, "min_spatial_std": 0.05}
    y = np.linspace(0.0, 1.0, 64, dtype=np.float32)[:, None, None]
    x = np.linspace(0.0, 1.0, 64, dtype=np.float32)[None, :, None]
    ref = np.concatenate([y * np.ones_like(x), x * np.ones_like(y), 0.5 * (x + y)], axis=-1)
    ref_path = tmp_path / "native.npy"
    np.save(ref_path, ref)
    native = {"artifact": str(ref_path)}

    cand_dir = tmp_path / "cand"
    cand_dir.mkdir()
    rgb = np.floor(ref * 255.0 + 0.5).astype(np.uint8)
    Image.fromarray(rgb, mode="RGB").save(cand_dir / "ok.png")
    assert check_glm_image_parity({"artifact_directory": str(cand_dir), "image_artifacts": ["ok.png"]}, native, gate)[0] is True

    Image.fromarray(rgb[:, :, 0], mode="L").save(cand_dir / "gray.png")
    assert check_glm_image_parity({"artifact_directory": str(cand_dir), "image_artifacts": ["gray.png"]}, native, gate)[0] is False

    Image.fromarray(255 - rgb, mode="RGB").save(cand_dir / "inv.png")
    assert check_glm_image_parity({"artifact_directory": str(cand_dir), "image_artifacts": ["inv.png"]}, native, gate)[0] is False

    solid_red = np.broadcast_to(np.array([255, 0, 0], dtype=np.uint8), rgb.shape).copy()
    Image.fromarray(solid_red, mode="RGB").save(cand_dir / "red.png")
    assert check_glm_image_parity({"artifact_directory": str(cand_dir), "image_artifacts": ["red.png"]}, native, gate)[0] is False
    solid_ref = tmp_path / "solid_ref.npy"
    np.save(solid_ref, solid_red.astype(np.float32) / 255.0)
    assert check_glm_image_parity({"artifact_directory": str(cand_dir), "image_artifacts": ["red.png"]}, {"artifact": str(solid_ref)}, gate)[0] is None
    assert check_glm_image_parity({"artifact_directory": str(cand_dir), "image_artifacts": ["missing.png"]}, native, gate)[0] is None
