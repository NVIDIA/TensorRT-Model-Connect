# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native E4M3 decoding and 2D block scale indexing, independent Torch oracle."""

import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest
import torch
from tensorrt_model_connect.bundle_writer import BundleWriter


@pytest.fixture(scope="module", autouse=True)
def native_weights_consumer():
    build = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"])
    subprocess.run(
        ["cmake", "--build", str(build), "--parallel", "2", "--target", "test_minimax_m2_weights"],
        check=True,
        timeout=600,
    )


def run_projection(tmp_path, shape=(129, 131), invalid=None, unexpanded=False):
    generator = torch.Generator().manual_seed(42)
    packed = torch.randn(shape, generator=generator).to(torch.float8_e4m3fn)
    scales = torch.tensor([[0.25, 0.5], [1.0, 2.0]], dtype=torch.float32)
    expected = (
        packed.float()
        * scales.repeat_interleave(128, 0).repeat_interleave(128, 1)[: shape[0], : shape[1]]
    )
    bundle = tmp_path / "weights.bundle"
    inventory = {
        "projection.weight": {"section": "packed", "dtype": "float8_e4m3fn", "shape": list(shape)},
        "projection.weight_scale_inv": {"section": "scale", "dtype": "float32", "shape": [2, 2]},
    }
    if invalid == "shape":
        inventory["projection.weight_scale_inv"]["shape"] = [1, 4]
    elif invalid == "negative":
        scales[1, 1] = -1
    elif invalid == "nan":
        packed.view(torch.uint8)[0, 0] = 127
    writer = BundleWriter(bundle)
    writer.set_header(family="minimax_m2", task="text_continuation", backend="trt")
    writer.add_bytes("weights.json", json.dumps(inventory).encode())
    writer.add_bytes("packed", packed.view(torch.uint8).numpy().tobytes())
    writer.add_bytes("scale", scales.numpy().tobytes())
    writer.finish()
    binary = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"]) / "test_minimax_m2_weights"
    mode = ["packed"] if unexpanded else []
    result = subprocess.run(
        [str(binary), str(bundle), *map(str, shape), *mode], capture_output=True, text=True
    )
    if unexpanded:
        return result, packed.view(torch.uint8).numpy().reshape(-1), scales
    return result, expected.numpy().reshape(-1)


def test_native_block_dequantization_handles_partial_row_and_column_blocks(tmp_path):
    result, expected = run_projection(tmp_path)
    assert result.returncode == 0, result.stderr
    np.testing.assert_array_equal(json.loads(result.stdout), expected)


@pytest.mark.parametrize("invalid", ["shape", "negative", "nan"])
def test_native_rejects_invalid_weight_payload(tmp_path, invalid):
    result, _ = run_projection(tmp_path, invalid=invalid)
    assert result.returncode != 0


def test_packed_projection_keeps_source_bytes_and_block_scales(tmp_path):
    result, expected, scales = run_projection(tmp_path, unexpanded=True)
    assert result.returncode == 0, result.stderr
    observed = json.loads(result.stdout)
    np.testing.assert_array_equal(np.array(observed["weight"], np.uint8), expected)
    np.testing.assert_array_equal(
        np.array(observed["scale"], np.float32), scales.numpy().reshape(-1)
    )
    assert observed["scale_shape"] == [2, 2]


@pytest.mark.parametrize("invalid", ["shape", "negative"])
def test_packed_projection_rejects_invalid_scales(tmp_path, invalid):
    result, _, _ = run_projection(tmp_path, invalid=invalid, unexpanded=True)
    assert result.returncode != 0
