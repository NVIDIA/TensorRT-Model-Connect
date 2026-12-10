# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import subprocess
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def image_ops():
    root = os.environ.get("TRTMC_NATIVE_BUILD_DIR")
    if not root:
        pytest.skip("native image-ops tool not built")
    binary = Path(root) / "videomt_image_ops_tool"
    assert binary.is_file(), f"missing image-ops tool: {binary}"
    return binary


def test_nonsquare_processor_matches_transformers(image_ops, tmp_path):
    from transformers import VideomtVideoProcessor

    processor = VideomtVideoProcessor(size={"height": 32, "width": 32})
    rng = np.random.default_rng(0)
    pixels = rng.integers(0, 256, (19, 61, 3), dtype=np.uint8)
    raw, output = tmp_path / "input.rgb8", tmp_path / "processed.f32"
    pixels.tofile(raw)
    subprocess.run(
        [
            str(image_ops),
            "preprocess",
            str(raw),
            "19",
            "61",
            "32",
            "32",
            str(processor.rescale_factor),
            *map(str, processor.image_mean),
            *map(str, processor.image_std),
            str(output),
        ],
        check=True,
        timeout=15,
    )
    want = processor(videos=[[pixels]], return_tensors="pt")["pixel_values_videos"][0, 0].numpy()
    got = np.fromfile(output, dtype=np.float32).reshape(3, 32, 32)
    np.testing.assert_array_equal(got, want)


def test_bilinear_resize_before_argmax(image_ops, tmp_path):
    import torch
    import torch.nn.functional as F

    # The near tie disappears if the scores are stored in FP16 or BF16.
    values = np.array([[[1.0, 1.2]], [[1.0001, 0.8]]], dtype=np.float32)
    raw, output = tmp_path / "scores.f32", tmp_path / "labels.i32"
    values.tofile(raw)
    subprocess.run(
        [str(image_ops), "argmax", str(raw), "2", "1", "2", "3", "9", str(output)],
        check=True,
        timeout=15,
    )
    scores = torch.from_numpy(values).unsqueeze(0)
    want = F.interpolate(scores, size=(3, 9), mode="bilinear", align_corners=False)[0].argmax(0)
    assert want[0, 0].item() == 1 and want[0, -1].item() == 0
    nearest_labels = F.interpolate(scores.argmax(1, keepdim=True).float(), size=(3, 9))[0, 0]
    assert not torch.equal(nearest_labels, want)
    for dtype in (torch.float16, torch.bfloat16):
        narrowed = F.interpolate(
            scores.to(dtype).float(), size=(3, 9), mode="bilinear", align_corners=False
        )[0].argmax(0)
        assert narrowed.ne(want).any()
    np.testing.assert_array_equal(np.fromfile(output, dtype=np.int32).reshape(3, 9), want.numpy())


def test_score_resize_preserves_fp32_coordinate_at_tie(image_ops, tmp_path):
    # For width 2 -> 5, x=1 lies at 0.1. A separately rounded product and subtraction
    # yields 0.100000024, but the fused coordinate is 0.10000001 and class zero wins.
    values = np.array([[[0.10000002, 0.10000002]], [[0.0, 1.0]]], dtype=np.float32)
    raw, output = tmp_path / "tie.f32", tmp_path / "tie.i32"
    values.tofile(raw)
    subprocess.run(
        [str(image_ops), "argmax", str(raw), "2", "1", "2", "1", "5", str(output)],
        check=True,
        timeout=15,
    )
    np.testing.assert_array_equal(np.fromfile(output, dtype=np.int32), [0, 0, 1, 1, 1])
