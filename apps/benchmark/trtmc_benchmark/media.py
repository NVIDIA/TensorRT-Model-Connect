# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare the initial image an image-to-video Task requires, before the worker starts.

An initial_image_text_to_video Task makes video at its bundle's size and takes
an initial image of exactly that size: the caller resizes (Stable Video
Diffusion, Wan 2.2). Its E2E test center-crops the photograph to the video
aspect and resizes it; a testcase that only states ``initial_image: true``
leaves the picture to the benchmark. This runs outside the timed calls.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from .types import BenchmarkError, ResolvedCase


def prepare_initial_image(case: ResolvedCase, request: dict[str, Any], case_dir: Path) -> None:
    """Point ``request["image_path"]`` at an image of the request's video size."""
    if case.effective_task != "initial_image_text_to_video":
        return
    width, height = request.get("width"), request.get("height")
    if not all(type(value) is int and value > 0 for value in (width, height)):
        return
    path = request.get("image_path")
    if path is None:
        if _testcase(case).get("initial_image") is True:
            request["image_path"] = str(_synthetic_image(case_dir, width, height))
        return
    request["image_path"] = str(_cover(Path(path), case_dir, width, height))


def _testcase(case: ResolvedCase) -> Mapping[str, Any]:
    return next(
        (item for item in case.model.testcases if item.get("name") == case.testcase_name), {}
    )


def _pillow():
    try:
        from PIL import Image
    except ImportError as error:
        raise BenchmarkError("preparing the initial image requires Pillow") from error
    return Image


def _cover(source: Path, case_dir: Path, width: int, height: int) -> Path:
    """Center-crop to the video aspect, then resize, as the E2E tests do."""
    Image = _pillow()
    with Image.open(source) as opened:
        image = opened.convert("RGB")
    if image.size == (width, height):
        return source
    crop_width = min(image.width, round(image.height * width / height))
    crop_height = min(image.height, round(crop_width * height / width))
    left = (image.width - crop_width) // 2
    top = (image.height - crop_height) // 2
    image = image.crop((left, top, left + crop_width, top + crop_height))
    image = image.resize((width, height), Image.Resampling.LANCZOS)
    target = case_dir / f"initial-image-{width}x{height}.png"
    image.save(target)
    return target


def _synthetic_image(case_dir: Path, width: int, height: int) -> Path:
    """A fixed color gradient: the same input on every run."""
    Image = _pillow()
    pixels = bytes(
        value
        for y in range(height)
        for x in range(width)
        for value in (255 * x // max(width - 1, 1), 255 * y // max(height - 1, 1), 128)
    )
    target = case_dir / f"initial-image-{width}x{height}.png"
    Image.frombytes("RGB", (width, height), pixels).save(target)
    return target
