# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import subprocess
from pathlib import Path

import pytest

from tensorrt_model_connect.bundle_writer import BundleWriter

pytestmark = [pytest.mark.gpu, pytest.mark.trt]


_METADATA = (
    b'{"image_size": 384, "resize_size": 438,'
    b' "image_mean": [0.485, 0.456, 0.406], "image_std": [0.229, 0.224, 0.225],'
    b' "labels": ["class"], "vocabulary_id": ""}'
)


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        (b'"image_size": 384', b'"image_size": 224, "image_size": 384', "contains a duplicate key"),
        (b'["class"]', b'["class", ""]', "requires names for classes without a vocabulary"),
        (
            b"[0.485, 0.456, 0.406]",
            b"[0.485, 0.456, 0.406, 0.0]",
            "requires three values for image_mean",
        ),
        (b"0.229", b"1e300", "has out-of-range image_std"),
    ],
    ids=["duplicate-key", "anonymous-class", "extra-rgb-channel", "overflowing-std"],
)
def test_runtime_rejects_bad_metadata_before_loading_the_engine(tmp_path, old, new, message):
    bundle = tmp_path / "bad-metadata.bundle"
    writer = BundleWriter(bundle)
    writer.set_header(family="deit", task="image_to_class_scores", backend="trt")
    writer.add_bytes("model.plan", b"unused plan")
    writer.add_bytes("runtime.json", _METADATA.replace(old, new))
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
    assert f"deit runtime.json {message}" in completed.stdout + completed.stderr
