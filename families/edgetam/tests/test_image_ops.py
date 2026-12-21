# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-side preprocessing and mask-upsampling parity tests vs Sam2ImageProcessorFast."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import numpy as np
import pytest


def _tool_path() -> Path:
    build_dir = os.environ.get("TRTMC_NATIVE_BUILD_DIR")
    if not build_dir:
        pytest.skip("TRTMC_NATIVE_BUILD_DIR is not set")
    tool = Path(build_dir) / "edgetam_image_ops_tool"
    if not tool.is_file():
        subprocess.run(
            ["cmake", "--build", build_dir, "--target", "edgetam_image_ops_tool"],
            check=True,
        )
    assert tool.is_file(), f"missing {tool}"
    return tool


@pytest.mark.parametrize(
    "height,width",
    [(382, 640), (640, 382), (1024, 1024), (17, 53), (1500, 900)],
)
def test_preprocess_uint8_matches_sam2_fast_processor(
    tmp_path: Path, height: int, width: int
) -> None:
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    tool = _tool_path()

    rng = np.random.default_rng(height * 1000 + width)
    rgb = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    in_path = tmp_path / "in.u8"
    out_path = tmp_path / "out.f32"
    in_path.write_bytes(rgb.tobytes())

    subprocess.run(
        [str(tool), "preprocess-u8", str(in_path), str(height), str(width), "1024", str(out_path)],
        check=True,
    )
    native = np.frombuffer(out_path.read_bytes(), dtype=np.float32).reshape(3, 1024, 1024)

    ip = transformers.Sam2ImageProcessorFast(
        size={"height": 1024, "width": 1024},
        mask_size={"height": 256, "width": 256},
        do_resize=True,
        resample=2,
        do_rescale=True,
        rescale_factor=1.0 / 255.0,
        do_normalize=True,
        image_mean=[0.485, 0.456, 0.406],
        image_std=[0.229, 0.224, 0.225],
    )
    ref = ip(images=torch.from_numpy(rgb.copy()).permute(2, 0, 1), return_tensors="pt")[
        "pixel_values"
    ][0].numpy()

    max_diff = float(np.max(np.abs(native - ref)))
    assert max_diff <= 1e-5, f"uint8 preprocess drift for {height}x{width}: {max_diff}"


@pytest.mark.parametrize("height,width", [(382, 640), (200, 150)])
def test_preprocess_float32_matches_sam2_fast_processor(
    tmp_path: Path, height: int, width: int
) -> None:
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    tool = _tool_path()

    rng = np.random.default_rng(height * 31 + width)
    rgb = rng.random((height, width, 3), dtype=np.float32)
    in_path = tmp_path / "in.f32"
    out_path = tmp_path / "out.f32"
    in_path.write_bytes(rgb.tobytes())

    subprocess.run(
        [str(tool), "preprocess-f32", str(in_path), str(height), str(width), "1024", str(out_path)],
        check=True,
    )
    native = np.frombuffer(out_path.read_bytes(), dtype=np.float32).reshape(3, 1024, 1024)

    ip = transformers.Sam2ImageProcessorFast(
        size={"height": 1024, "width": 1024},
        mask_size={"height": 256, "width": 256},
        do_resize=True,
        resample=2,
        do_rescale=False,
        do_normalize=True,
        image_mean=[0.485, 0.456, 0.406],
        image_std=[0.229, 0.224, 0.225],
    )
    ref = ip(images=torch.from_numpy(rgb.copy()).permute(2, 0, 1), return_tensors="pt")[
        "pixel_values"
    ][0].numpy()

    max_diff = float(np.max(np.abs(native - ref)))
    assert max_diff <= 1e-5, f"float32 preprocess drift for {height}x{width}: {max_diff}"


@pytest.mark.parametrize("dst_h,dst_w", [(382, 640), (500, 200), (256, 256), (13, 29)])
def test_upsample_masks_matches_post_process_masks(tmp_path: Path, dst_h: int, dst_w: int) -> None:
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    tool = _tool_path()

    rng = np.random.default_rng(dst_h * 17 + dst_w)
    low_res = rng.standard_normal((3, 256, 256)).astype(np.float32)
    in_path = tmp_path / "low.f32"
    out_path = tmp_path / "high.f32"
    in_path.write_bytes(low_res.tobytes())

    subprocess.run(
        [
            str(tool),
            "upsample",
            str(in_path),
            "3",
            "256",
            "256",
            str(dst_h),
            str(dst_w),
            str(out_path),
        ],
        check=True,
    )
    native = np.frombuffer(out_path.read_bytes(), dtype=np.float32).reshape(3, dst_h, dst_w)

    ip = transformers.Sam2ImageProcessorFast(
        size={"height": 1024, "width": 1024},
        mask_size={"height": 256, "width": 256},
    )
    ref = ip.post_process_masks(
        torch.from_numpy(low_res[None, None, ...]),
        original_sizes=[[dst_h, dst_w]],
        binarize=False,
    )[0][0].numpy()

    max_diff = float(np.max(np.abs(native - ref)))
    assert max_diff <= 5e-5, f"mask upsample drift for {dst_h}x{dst_w}: {max_diff}"
