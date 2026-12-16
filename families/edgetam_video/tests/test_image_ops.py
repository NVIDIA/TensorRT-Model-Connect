# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native C++ image_ops parity against Sam2VideoVideoProcessor and PyTorch."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

pytestmark = [pytest.mark.trt]

SHAPES = (
    (320, 448),
    (480, 640),
    (1024, 1024),
    (1200, 800),
    (95, 311),
)


def _tool() -> Path:
    build_dir = os.environ.get("TRTMC_NATIVE_BUILD_DIR")
    assert build_dir, "test_image_ops requires TRTMC_NATIVE_BUILD_DIR"
    exe = Path(build_dir) / "edgetam_video_image_ops_tool"
    assert exe.is_file(), f"missing native helper {exe}"
    return exe


def _run(*args: object) -> bytes:
    proc = subprocess.run(
        [str(_tool()), *(str(a) for a in args)],
        check=True,
        capture_output=True,
        timeout=120,
    )
    return proc.stdout


@pytest.mark.parametrize("height,width", SHAPES)
def test_preprocess_matches_sam2_video_processor(height: int, width: int, tmp_path: Path) -> None:
    import torch
    from transformers.models.sam2_video.video_processing_sam2_video import Sam2VideoVideoProcessor

    rng = np.random.default_rng(height * 1009 + width)
    frame_u8 = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    raw_in = tmp_path / "frame.u8"
    frame_u8.tofile(raw_in)

    raw_bytes = _run("preprocess_u8", raw_in, height, width, 1024)
    actual = np.frombuffer(raw_bytes, dtype=np.float32).reshape(3, 1024, 1024)

    vp = Sam2VideoVideoProcessor(size={"height": 1024, "width": 1024})
    expected = (
        vp(videos=torch.from_numpy(frame_u8[None, ...]), return_tensors="pt")
        .pixel_values_videos[0, 0]
        .numpy()
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=2e-6)


@pytest.mark.parametrize("src_hw,dst_hw", [((240, 360), (256, 256)), ((1024, 1024), (256, 256))])
def test_float_antialias_resize_matches_pytorch(
    src_hw: tuple[int, int], dst_hw: tuple[int, int], tmp_path: Path
) -> None:
    import torch
    import torch.nn.functional as F

    rng = np.random.default_rng(17)
    arr = rng.standard_normal(src_hw, dtype=np.float32)
    in_p = tmp_path / "in.f32"
    arr.tofile(in_p)

    raw_bytes = _run("resize_float_aa", in_p, src_hw[0], src_hw[1], dst_hw[0], dst_hw[1])
    actual = np.frombuffer(raw_bytes, dtype=np.float32).reshape(dst_hw)
    expected = (
        F.interpolate(
            torch.from_numpy(arr)[None, None],
            size=dst_hw,
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )
        .squeeze()
        .numpy()
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=2e-5)


def test_half_pixel_bilinear_and_conv4x4_match_pytorch(tmp_path: Path) -> None:
    import torch
    import torch.nn.functional as F

    rng = np.random.default_rng(99)
    logits = rng.standard_normal((2, 256, 256), dtype=np.float32)
    in_p = tmp_path / "logits.f32"
    logits.tofile(in_p)

    raw_bytes = _run("resize_bilinear", in_p, 2, 256, 256, 320, 448)
    actual = np.frombuffer(raw_bytes, dtype=np.float32).reshape(2, 320, 448)
    expected = (
        F.interpolate(
            torch.from_numpy(logits)[None], size=(320, 448), mode="bilinear", align_corners=False
        )
        .squeeze(0)
        .numpy()
    )
    np.testing.assert_allclose(actual, expected, rtol=5e-5, atol=5e-5)

    mask = rng.integers(0, 2, size=(64, 64)).astype(np.float32)
    wb = rng.standard_normal((17,), dtype=np.float32)
    m_in = tmp_path / "m.f32"
    wb_in = tmp_path / "wb.f32"
    mask.tofile(m_in)
    wb.tofile(wb_in)
    raw_c = _run("conv4x4", m_in, 64, wb_in)
    actual_c = np.frombuffer(raw_c, dtype=np.float32).reshape(16, 16)
    expected_c = (
        F.conv2d(
            torch.from_numpy(mask)[None, None],
            torch.from_numpy(wb[:16]).reshape(1, 1, 4, 4),
            torch.from_numpy(wb[16:17]),
            stride=4,
        )
        .squeeze()
        .numpy()
    )
    np.testing.assert_allclose(actual_c, expected_c, rtol=1e-5, atol=1e-5)


def test_native_tool_rejects_nonfinite_float_input(tmp_path: Path) -> None:
    arr = np.zeros((16, 16), dtype=np.float32)
    arr[3, 4] = np.nan
    in_p = tmp_path / "nan.f32"
    arr.tofile(in_p)
    res = subprocess.run(
        [str(_tool()), "resize_float_aa", str(in_p), "16", "16", "8", "8"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res.returncode != 0
    assert "non-finite" in res.stderr
