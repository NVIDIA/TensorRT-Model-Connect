# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import os
from pathlib import Path
import subprocess

import pytest

from tensorrt_model_connect.bundle_writer import BundleWriter


@pytest.mark.e2e
@pytest.mark.trt
@pytest.mark.parametrize(
    ("runtime_json", "diagnostic"),
    [
        (b'{"schema_version":1,"schema_version":1}', "duplicate runtime field"),
        (b'{"schema_version":1.0}', "invalid runtime field: schema_version"),
        (b'{"schema_version":1}\0', "manifest contains a NUL"),
    ],
)
def test_rejects_invalid_runtime_metadata_before_loading_plans(tmp_path, runtime_json, diagnostic):
    bundle = tmp_path / "invalid.bundle"
    writer = BundleWriter(bundle)
    writer.set_header(family="xcodec", task="audio_codec", backend="trt")
    writer.add_bytes("runtime.json", runtime_json)
    writer.finish()

    runtime_root = os.environ.get("TRTMC_RUNTIME_ROOT")
    if runtime_root is None:
        pytest.skip("requires a built X-Codec runtime (TRTMC_RUNTIME_ROOT)")
    runtime = Path(runtime_root)
    binary = Path(os.environ.get("TRTMC_BINARY", runtime / "trtmc"))
    result = subprocess.run(
        [
            str(binary),
            "encode-audio",
            str(bundle),
            "--runtime-root",
            str(runtime),
            "--input",
            str(tmp_path / "unused.wav"),
            "--output",
            str(tmp_path / "unused.json"),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode != 0
    assert diagnostic in result.stderr
