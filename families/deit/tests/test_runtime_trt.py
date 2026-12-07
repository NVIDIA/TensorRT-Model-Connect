# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import subprocess
from pathlib import Path

import pytest

from tensorrt_model_connect.bundle_writer import BundleWriter

pytestmark = [pytest.mark.gpu, pytest.mark.trt]


def test_runtime_rejects_duplicate_metadata_before_loading_the_engine(tmp_path):
    bundle = tmp_path / "duplicate-metadata.bundle"
    writer = BundleWriter(bundle)
    writer.set_header(family="deit", task="image_to_class_scores", backend="trt")
    writer.add_bytes("model.plan", b"unused plan")
    writer.add_bytes(
        "runtime.json",
        b'{"image_size": 224, "image_size": 384, "resize_size": 438,'
        b' "image_mean": [0.485, 0.456, 0.406], "image_std": [0.229, 0.224, 0.225],'
        b' "labels": ["class"], "vocabulary_id": ""}',
    )
    writer.finish()

    image = Path(__file__).resolve().parent / "data/test_img.jpeg"
    completed = subprocess.run(
        [
            os.environ["TRTMC_BINARY"],
            "classify",
            str(bundle),
            "--runtime-root",
            os.environ["TRTMC_RUNTIME_ROOT"],
            "--task",
            "image_to_class_scores",
            "--image",
            str(image),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert completed.returncode != 0
    assert "deit runtime.json contains a duplicate key" in completed.stdout + completed.stderr
