# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native EoMT image operations against Transformers' EomtImageProcessorFast and PyTorch (CPU).

Runs the family's `eomt_image_ops_tool` on raw files and compares aspect-ratio sizing, uint8
antialiased bilinear resizing, full pad-and-normalize preprocessing, and unpadded score resize +
argmax against the official reference.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

_SIZE = 640
_RESCALE = 0.00392156862745098
_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)

_SOURCE_SHAPES = (
    (382, 640),
    (640, 640),
    (480, 640),
    (640, 480),
    (1000, 600),
    (600, 1000),
    (17, 23),
    (97, 1203),
    (1203, 97),
    (1, 1),
    (3, 7),
    (3, 11),
    (3, 10),
    (5, 10),
)


def _tool() -> Path:
    build = os.environ.get("TRTMC_NATIVE_BUILD_DIR")
    assert build, "the EoMT image-ops parity test requires TRTMC_NATIVE_BUILD_DIR"
    tool = Path(build) / "eomt_image_ops_tool"
    assert tool.is_file(), f"build the family's CTest targets first: {tool}"
    return tool


def _run(*arguments) -> str:
    completed = subprocess.run(
        [str(_tool()), *(str(value) for value in arguments)],
        check=True,
        capture_output=True,
        text=True,
        timeout=300,
    )
    return completed.stdout.strip()


def _image(seed: int, height: int, width: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, size=(height, width, 3), dtype=np.uint8)


@pytest.mark.parametrize("source", _SOURCE_SHAPES, ids=[f"{h}x{w}" for h, w in _SOURCE_SHAPES])
def test_processed_size_matches_transformers(source: tuple[int, int]) -> None:
    from transformers.image_transforms import get_size_with_aspect_ratio

    expected = get_size_with_aspect_ratio(source, _SIZE, _SIZE)
    out_h, out_w = map(int, _run("size", source[0], source[1], _SIZE, _SIZE).split())
    assert (out_h, out_w) == expected


@pytest.mark.parametrize(
    "source,target",
    [
        ((382, 640), (382, 640)),
        ((1000, 600), (640, 384)),
        ((600, 1000), (384, 640)),
        ((97, 1203), (52, 640)),
        ((17, 23), (473, 640)),
        ((1, 1), (640, 640)),
    ],
)
def test_resize_matches_torchvision_uint8_antialias(
    source: tuple[int, int], target: tuple[int, int], tmp_path: Path
) -> None:
    import torch
    from torchvision.transforms.v2 import InterpolationMode
    from torchvision.transforms.v2 import functional as tvF

    image = _image(source[0] * 7919 + source[1], *source)
    image.tofile(tmp_path / "in.u8")
    _run("resize", tmp_path / "in.u8", *source, *target, tmp_path / "out.u8")
    actual = np.fromfile(tmp_path / "out.u8", dtype=np.uint8).reshape(target + (3,))

    tensor = torch.from_numpy(image).permute(2, 0, 1).contiguous()
    expected = (
        tvF.resize(tensor, list(target), interpolation=InterpolationMode.BILINEAR, antialias=True)
        .permute(1, 2, 0)
        .numpy()
    )
    assert np.array_equal(actual, expected)


@pytest.mark.parametrize(
    "source,size",
    [
        ((382, 640), 640),
        ((640, 640), 640),
        ((1000, 600), 640),
        ((600, 1000), 640),
        ((17, 23), 640),
        ((382, 640), 512),
    ],
)
def test_preprocess_matches_fast_processor(
    source: tuple[int, int], size: int, tmp_path: Path
) -> None:
    from PIL import Image
    from transformers import EomtImageProcessorFast

    processor = EomtImageProcessorFast(
        do_resize=True,
        size={"shortest_edge": size, "longest_edge": size},
        resample=Image.Resampling.BILINEAR,
        do_pad=True,
        do_split_image=False,
        do_rescale=True,
        rescale_factor=_RESCALE,
        do_normalize=True,
        image_mean=list(_MEAN),
        image_std=list(_STD),
    )
    image = _image(source[0] * 31 + source[1], *source)
    expected = processor(images=Image.fromarray(image), return_tensors="pt")["pixel_values"][
        0
    ].numpy()

    image.tofile(tmp_path / "in.u8")
    _run(
        "preprocess",
        tmp_path / "in.u8",
        *source,
        size,
        size,
        size,
        size,
        repr(_RESCALE),
        *map(repr, _MEAN),
        *map(repr, _STD),
        tmp_path / "out.f32",
    )
    actual = np.fromfile(tmp_path / "out.f32", dtype=np.float32).reshape(3, size, size)
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert np.array_equal(actual, expected)


@pytest.mark.parametrize(
    "valid,target",
    [
        ((10, 16), (10, 16)),
        ((10, 16), (37, 59)),
        ((16, 16), (16, 16)),
        ((16, 10), (50, 31)),
        ((1, 16), (5, 23)),
    ],
)
def test_unpad_resize_argmax_matches_torch(
    valid: tuple[int, int], target: tuple[int, int], tmp_path: Path
) -> None:
    import torch

    classes, score_h, score_w = 7, 16, 16
    rng = np.random.default_rng(valid[0] * 97 + target[0] * 13 + target[1])
    scores = rng.random((classes, score_h, score_w), dtype=np.float32)
    # Poison the padded area with large class-0 values to verify cropping removes them.
    scores[0, valid[0] :, :] = 100.0
    scores[0, :, valid[1] :] = 100.0
    scores.tofile(tmp_path / "scores.f32")

    _run(
        "argmax",
        tmp_path / "scores.f32",
        classes,
        score_h,
        score_w,
        *valid,
        *target,
        tmp_path / "labels.i32",
    )
    actual = np.fromfile(tmp_path / "labels.i32", dtype=np.int32).reshape(target)

    cropped = torch.from_numpy(scores[:, : valid[0], : valid[1]])
    resized = torch.nn.functional.interpolate(
        cropped[None], size=target, mode="bilinear", align_corners=False
    )[0]
    expected = resized.argmax(dim=0).numpy()
    top2 = torch.topk(resized, 2, dim=0).values
    decided = (top2[0] - top2[1]).numpy() > 1e-5
    assert decided.mean() > 0.99
    assert np.array_equal(actual[decided], expected[decided])


def test_unpad_matches_fast_processor_unpad_and_square_semantic_postprocess(tmp_path: Path) -> None:
    import torch
    from transformers import EomtImageProcessorFast

    processor = EomtImageProcessorFast(
        size={"shortest_edge": 16, "longest_edge": 16}, do_pad=True, do_split_image=False
    )
    classes, score_h, score_w = 5, 16, 16
    scores = np.random.default_rng(77).random((classes, score_h, score_w), dtype=np.float32)
    scores[0, 10:, :] = 100.0
    scores.tofile(tmp_path / "scores.f32")

    # Non-square (10x16): matches processor.unpad_image(), excluding poisoned padded rows 10..15.
    _run(
        "argmax",
        tmp_path / "scores.f32",
        classes,
        score_h,
        score_w,
        10,
        16,
        10,
        16,
        tmp_path / "ns.i32",
    )
    actual_ns = np.fromfile(tmp_path / "ns.i32", dtype=np.int32).reshape(10, 16)
    expected_ns = (
        processor.unpad_image(torch.from_numpy(scores)[None], [(10, 16)], processor.size)[0]
        .argmax(dim=0)
        .numpy()
    )
    assert np.array_equal(actual_ns, expected_ns)

    # Square (16x16): no padding, identical to resizing full canvas as post_process_semantic_segmentation.
    _run(
        "argmax",
        tmp_path / "scores.f32",
        classes,
        score_h,
        score_w,
        16,
        16,
        16,
        16,
        tmp_path / "sq.i32",
    )
    actual_sq = np.fromfile(tmp_path / "sq.i32", dtype=np.int32).reshape(16, 16)
    expected_sq = torch.from_numpy(scores).argmax(dim=0).numpy()
    assert np.array_equal(actual_sq, expected_sq)
