# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the HunyuanDiT qualification reference inputs and parity validator."""

from __future__ import annotations

import base64

import numpy as np
from PIL import Image

from families.hunyuandit.reference.inputs import records
from families.hunyuandit.reference.validation import check_hunyuandit_parity


def test_hunyuandit_inputs_prefix_and_latent_shape():
    five = records(5)
    assert len(five) == 5
    assert records(1) == five[:1]
    for item in five:
        req = item["request"]
        assert (req["height"], req["width"], req["num_steps"]) == (1024, 1024, 25)
        assert req["guidance_scale"] == 5.0
        raw = base64.b64decode(req["initial_latents_path"]["$file"]["b64"])
        assert len(raw) == 1 * 4 * 128 * 128 * 4


def test_hunyuandit_parity_validator_rgb8_std_and_mode(tmp_path):
    gate = {"expected_height": 32, "expected_width": 32, "min_psnr_db": 22.0, "min_std": 5.0}
    ref = np.linspace(0.0, 1.0, 32 * 32 * 3, dtype=np.float32).reshape(32, 32, 3)
    ref_path = tmp_path / "native.npy"
    np.save(ref_path, ref)
    native = {"artifact": str(ref_path)}

    cand_dir = tmp_path / "cand"
    cand_dir.mkdir()
    rgb = np.floor(ref * 255.0 + 0.5).astype(np.uint8)
    Image.fromarray(rgb, mode="RGB").save(cand_dir / "ok.png")
    assert check_hunyuandit_parity({"artifact_directory": str(cand_dir), "image_artifacts": ["ok.png"]}, native, gate)[0] is True

    Image.fromarray(np.full_like(rgb, 128), mode="RGB").save(cand_dir / "flat.png")
    assert check_hunyuandit_parity({"artifact_directory": str(cand_dir), "image_artifacts": ["flat.png"]}, native, gate)[0] is False

    # Solid non-gray color has large inter-channel std but zero per-channel spatial std.
    solid_red = np.broadcast_to(np.array([255, 0, 0], dtype=np.uint8), rgb.shape).copy()
    Image.fromarray(solid_red, mode="RGB").save(cand_dir / "red.png")
    assert check_hunyuandit_parity({"artifact_directory": str(cand_dir), "image_artifacts": ["red.png"]}, native, gate)[0] is False
    solid_ref = tmp_path / "solid_ref.npy"
    np.save(solid_ref, solid_red.astype(np.float32) / 255.0)
    assert check_hunyuandit_parity({"artifact_directory": str(cand_dir), "image_artifacts": ["red.png"]}, {"artifact": str(solid_ref)}, gate)[0] is None

    Image.fromarray(rgb[:, :, 0], mode="L").save(cand_dir / "gray.png")
    assert check_hunyuandit_parity({"artifact_directory": str(cand_dir), "image_artifacts": ["gray.png"]}, native, gate)[0] is False
    assert check_hunyuandit_parity({"artifact_directory": str(cand_dir), "image_artifacts": ["missing.png"]}, native, gate)[0] is None
